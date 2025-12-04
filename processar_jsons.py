#!/usr/bin/env python3
"""
Processa vários arquivos JSONL já chunkados, limpando o texto e:

- MODO FINETUNE: gera um JSONL único, pronto para fine-tuning de LLM
- MODO RAG: cria (ou atualiza) um índice vetorial (ChromaDB) para RAG

Cada JSONL de entrada deve ter, pelo menos, os campos:
    {
        "text": "...",
        "source": "arquivo.pdf",
        "chunk_id": 1,
        ...
    }

Uso (fine-tuning):
    python processar_jsons.py \
        --mode finetune \
        --out-json dataset_finetune.jsonl \
        input1.jsonl input2.jsonl ...

Uso (RAG):
    python processar_jsons.py \
        --mode rag \
        --db-path ./rag_db \
        input1.jsonl input2.jsonl ...

Requisitos (apenas para modo RAG):
    pip install sentence-transformers chromadb
"""

import os
import re
import sys
import json
import argparse
from pathlib import Path

# Desabilita GPU para evitar problemas com GPUs antigas (ex.: MX150)
os.environ["CUDA_VISIBLE_DEVICES"] = ""


# ============
# LIMPEZA DE TEXTO
# ============

# Padrões de "lixo" típicos de editoras / disclaimers (ajuste à sua realidade)
LIXO_PATTERNS = [
    r"Virtualbooks",
    r"www\.virtualbooks\.com\.br",
    r"Copyright",
    r"Direitos Autorais",
    r"Todos os direitos reservados",
]


def parece_lixo(text: str) -> bool:
    """Heurística simples para detectar chunks de puro boilerplate/editor."""
    for pat in LIXO_PATTERNS:
        if re.search(pat, text, flags=re.IGNORECASE):
            return True
    return False


def limpar_texto(text: str) -> str:
    """
    Limpa texto de chunk:
    - remove números de página isolados
    - des-hifeniza palavras cortadas por quebra de linha
    - normaliza espaços e quebras de linha
    """
    if not text:
        return ""

    # Remove linhas que são apenas números (página)
    text = re.sub(r"^\s*\d+\s*$", "", text, flags=re.MULTILINE)

    # Des-hifeniza: "mostra-\nram" -> "mostraram"
    text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

    # Normaliza quebras de linha e espaços
    text = text.replace("\r", "\n")
    # Múltiplas quebras de linha -> no máximo duas
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Múltiplos espaços/tabs -> um espaço
    text = re.sub(r"[ \t]+", " ", text)

    return text.strip()


# ============
# MODO FINETUNE
# ============

def processar_para_finetune(jsonl_paths, out_json: Path):
    """
    Lê vários JSONL, limpa os registros e grava um único JSONL de saída,
    pronto para fine-tuning de LLM.
    """
    total_in = 0
    total_out = 0

    with out_json.open("w", encoding="utf-8") as fout:
        for jsonl_path in jsonl_paths:
            print(f"[FINETUNE] Processando: {jsonl_path}")
            with jsonl_path.open("r", encoding="utf-8") as fin:
                line_num = 0
                for line in fin:
                    line_num += 1
                    line = line.strip()
                    if not line:
                        continue

                    total_in += 1

                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError as e:
                        print(f"  [AVISO] Linha {line_num} inválida em {jsonl_path}: {e}")
                        continue

                    txt = rec.get("text", "")
                    if not txt:
                        continue

                    # Filtra boilerplate/lixo
                    if parece_lixo(txt):
                        continue

                    txt_clean = limpar_texto(txt)
                    if not txt_clean:
                        continue

                    rec["text"] = txt_clean

                    # Escreve registro limpo
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    total_out += 1

    print(f"\n[FINETUNE] Linhas lidas: {total_in}")
    print(f"[FINETUNE] Linhas gravadas (limpas): {total_out}")
    print(f"[FINETUNE] Dataset salvo em: {out_json}")


# ============
# MODO RAG
# ============

def processar_para_rag(jsonl_paths, db_path: Path):
    """
    Lê vários JSONL limpos, cria/atualiza um índice vetorial ChromaDB.

    - Usa SentenceTransformers para embeddings
    - Cria/usa collection "pdfs_rag"
    - IDs são únicos por arquivo+linha: "<arquivo.jsonl>:<linha>"
    """
    try:
        from sentence_transformers import SentenceTransformer
        import chromadb
        from chromadb.config import Settings
    except ImportError:
        print("Erro: para modo 'rag' é necessário instalar:")
        print("  pip install sentence-transformers chromadb")
        sys.exit(1)

    EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    COLLECTION_NAME = "pdfs_rag"
    BATCH_SIZE = 64

    print(f"[RAG] Usando banco vetorial em: {db_path}")
    client = chromadb.PersistentClient(
        path=str(db_path),
        settings=Settings(allow_reset=False)
    )
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    print(f"[RAG] Carregando modelo de embeddings ({EMBEDDING_MODEL}) em CPU...")
    embedder = SentenceTransformer(EMBEDDING_MODEL, device="cpu")

    total_in = 0
    total_indexed = 0

    for jsonl_path in jsonl_paths:
        print(f"\n[RAG] Processando JSONL: {jsonl_path}")
        ids, docs, metas = [], [], []
        line_num = 0

        with jsonl_path.open("r", encoding="utf-8") as fin:
            for line in fin:
                line_num += 1
                line = line.strip()
                if not line:
                    continue

                total_in += 1

                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"  [AVISO] Linha {line_num} inválida em {jsonl_path}: {e}")
                    continue

                txt = rec.get("text", "")
                if not txt:
                    continue

                # Limpa texto (mesma lógica do modo finetune)
                if parece_lixo(txt):
                    continue

                txt_clean = limpar_texto(txt)
                if not txt_clean:
                    continue

                # Atualiza o texto limpo no registro
                rec["text"] = txt_clean

                # Cria ID único baseado no arquivo + linha
                doc_id = f"{jsonl_path.name}:{line_num}"

                ids.append(doc_id)
                docs.append(txt_clean)

                # Metadados: tudo menos o campo "text"
                meta = {k: v for k, v in rec.items() if k != "text"}
                metas.append(meta)

                if len(ids) >= BATCH_SIZE:
                    emb = embedder.encode(
                        docs,
                        show_progress_bar=False,
                        convert_to_numpy=True
                    )
                    embeddings = emb.tolist()

                    collection.add(
                        ids=ids,
                        documents=docs,
                        metadatas=metas,
                        embeddings=embeddings,
                    )

                    total_indexed += len(ids)
                    ids, docs, metas = [], [], []

        # Último lote desse arquivo
        if ids:
            emb = embedder.encode(
                docs,
                show_progress_bar=True,
                convert_to_numpy=True
            )
            embeddings = emb.tolist()

            collection.add(
                ids=ids,
                documents=docs,
                metadatas=metas,
                embeddings=embeddings,
            )
            total_indexed += len(ids)

        print(f"[RAG]  -> Finalizado {jsonl_path} (linhas lidas: {line_num})")

    print(f"\n[RAG] Linhas lidas (brutas): {total_in}")
    print(f"[RAG] Chunks indexados (limpos): {total_indexed}")
    print(f"[RAG] DB pronto em: {db_path}")


# ============
# MAIN / CLI
# ============

def main():
    parser = argparse.ArgumentParser(
        description="Processa vários JSONL para fine-tuning ou RAG (com limpeza de texto)."
    )
    parser.add_argument(
        "--mode",
        choices=["finetune", "rag"],
        required=True,
        help="Modo de operação: 'finetune' ou 'rag'.",
    )
    parser.add_argument(
        "--out-json",
        type=str,
        help="Caminho do JSONL de saída (apenas para mode=finetune).",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        help="Caminho da pasta do banco vetorial Chroma (apenas para mode=rag).",
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Arquivos JSONL de entrada.",
    )

    args = parser.parse_args()

    jsonl_paths = [Path(p) for p in args.inputs]
    for p in jsonl_paths:
        if not p.exists():
            print(f"Erro: arquivo JSONL '{p}' não existe.")
            sys.exit(1)

    if args.mode == "finetune":
        if not args.out_json:
            print("Erro: --out-json é obrigatório no modo 'finetune'.")
            sys.exit(1)
        out_json = Path(args.out_json)
        processar_para_finetune(jsonl_paths, out_json)

    elif args.mode == "rag":
        if not args.db_path:
            print("Erro: --db-path é obrigatório no modo 'rag'.")
            sys.exit(1)
        db_path = Path(args.db_path)
        processar_para_rag(jsonl_paths, db_path)


if __name__ == "__main__":
    main()

