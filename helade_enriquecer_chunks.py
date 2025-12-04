#!/usr/bin/env python3
"""
Enriquece um JSONL de chunks com metadados usando um LLM via Ollama,
processando UM CHUNK POR VEZ.

Entrada: JSONL com linhas do tipo:
{
  "text": "...",
  "source": "arquivo.pdf",
  "chunk_id": 1
}

Saída: JSONL com os mesmos campos +:
  - title
  - author
  - category
  - language
  - entities
  - summary
  - keywords
  - microtag
  - highlights

Uso típico:
  python helade_enriquecer_chunks.py \
      --in helade_finetune_clean.jsonl \
      --out helade_enriched.jsonl \
      --model qwen2.5:latest
"""

import argparse
import json
import time
from pathlib import Path

import requests

# Limite de caracteres do texto enviado ao modelo para ANÁLISE.
# O texto completo continua no output.
MAX_CHARS_FOR_ANALYSIS = 6000

SYSTEM_PROMPT = """
Você é um sistema de enriquecimento de dados especializado em textos de
mitologia grega, literatura clássica, filosofia antiga e comentários modernos
sobre esse corpus.

Você recebe um objeto JSON com:
{
  "text": "...",
  "source": "arquivo.pdf",
  "chunk_id": 1
}

Sua tarefa é devolver UM ÚNICO objeto JSON contendo:

- O campo original "text" (sem alterar o conteúdo semântico; pode apenas normalizar espaços)
- Os campos originais "source" e "chunk_id"
- E os metadados adicionais:

1. "title": título da obra, inferido a partir de "source" e/ou do texto
2. "author": autor clássico ou moderno associado (ex.: Homero, Hesíodo, Platão, Eurípides, Sófocles, Esquilo, etc. ou autores modernos)
3. "category": escolha UMA entre:
   "mitologia grega",
   "filosofia antiga",
   "épica grega",
   "tragédia grega",
   "comédia grega",
   "historiografia",
   "lírica",
   "religião antiga",
   "genealogia dos deuses",
   "heróis e ciclos heroicos",
   "rituais e práticas",
   "descrição narrativa",
   "comentário moderno",
   "outros"
4. "language": escolha entre:
   "pt-BR", "pt-PT", "en", "es", "fr"
5. "entities": lista (array) com nomes próprios de personagens, deuses,
   figuras mitológicas ou autores importantes citados no chunk, sem repetições.
   Ex.: ["Zeus", "Atena", "Aquiles", "Homero"]
6. "summary": 1 ou 2 frases que resumam de forma específica e factual
   o conteúdo do chunk.
7. "keywords": array de 3 a 8 palavras-chave relevantes (nomes próprios,
   conceitos, episódios míticos, lugares, temas como sacrifício, guerra,
   justiça, vingança, genealogia, amor, hospitalidade, etc.).
8. "microtag": string curta como:
   "sobre um deus",
   "sobre um herói",
   "sobre genealogia",
   "sobre um diálogo filosófico",
   "sobre narrativa mítica",
   "comentário moderno",
   etc.
9. "highlights": array com 1 a 3 frases importantes EXTRAÍDAS diretamente
   de "text", sem alterar a redação.

REGRAS:
- NÃO remova conteúdo filosófico, poético ou narrativo.
- NÃO invente fatos mitológicos; use apenas o que está no texto ou inferências diretas.
- Se faltar informação (por exemplo, título exato), infira a partir de "source"
  e do conteúdo do texto da forma mais plausível.
- A saída DEVE ser um único JSON VÁLIDO (sem comentários, sem Markdown).
""".strip()


def preparar_registro_para_modelo(rec: dict) -> dict:
    """
    Cria uma versão do registro para enviar ao modelo,
    truncando o texto se for muito grande para análise.
    O texto completo permanece no registro original.
    """
    rec_for_model = {
        "text": rec.get("text", ""),
        "source": rec.get("source"),
        "chunk_id": rec.get("chunk_id"),
    }

    text = rec_for_model["text"]
    if text and len(text) > MAX_CHARS_FOR_ANALYSIS:
        rec_for_model["text"] = text[:MAX_CHARS_FOR_ANALYSIS]

    return rec_for_model


def chamar_ollama(model: str, registro: dict,
                  url: str = "http://localhost:11434/api/chat") -> dict:
    """
    Envia UM registro para o modelo no Ollama e devolve o JSON enriquecido.
    """
    rec_for_model = preparar_registro_para_modelo(registro)

    user_content = (
        "Enriqueça o seguinte registro JSON com os metadados especificados. "
        "Retorne APENAS um único objeto JSON válido:\n\n"
        + json.dumps(rec_for_model, ensure_ascii=False)
    )

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "num_predict": 512,
        },
    }

    resp = requests.post(url, json=payload, timeout=120)
    resp.raise_for_status()
    data = resp.json()

    content = data["message"]["content"].strip()

    # limpar possíveis blocos ```json ... ```
    if content.startswith("```"):
        content = content.strip()
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].strip()

    enriched = json.loads(content)

    # garantir que o texto e os campos base são exatamente os originais
    enriched["text"] = registro.get("text", "")
    enriched["source"] = registro.get("source")
    enriched["chunk_id"] = registro.get("chunk_id")

    return enriched


def processar_arquivo(in_path: Path, out_path: Path,
                      model: str, delay: float = 0.0):
    total = 0
    ok = 0
    errors = 0

    with in_path.open("r", encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        for line in fin:
            line = line.strip()
            if not line:
                continue

            total += 1

            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                errors += 1
                print(f"[ERRO] Linha {total}: JSON inválido, pulando.")
                continue

            try:
                enriched = chamar_ollama(model, rec)
                fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")
                ok += 1
            except Exception as e:
                errors += 1
                print(f"[ERRO] Linha {total}: {e}")
                # grava fallback com info de erro, para não perder o chunk
                fallback = rec.copy()
                fallback["enrichment_error"] = str(e)
                fout.write(json.dumps(fallback, ensure_ascii=False) + "\n")

            if delay > 0:
                time.sleep(delay)

            if total % 50 == 0:
                print(f"{total} linhas processadas ({ok} ok, {errors} erros)")

    print(f"\nConcluído: {total} linhas lidas, {ok} enriquecidas, {errors} com erro.")
    print(f"Saída: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_path", required=True,
                        help="JSONL de entrada")
    parser.add_argument("--out", dest="output_path", required=True,
                        help="JSONL de saída enriquecido")
    parser.add_argument("--model", dest="model", required=True,
                        help="Nome do modelo no Ollama (ex.: qwen2.5:latest)")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Delay (segundos) entre chamadas, opcional")
    args = parser.parse_args()

    in_path = Path(args.input_path)
    out_path = Path(args.output_path)

    if not in_path.exists():
        raise SystemExit(f"Arquivo de entrada não existe: {in_path}")

    print(f"Enriquecendo {in_path} -> {out_path} usando modelo {args.model}")
    processar_arquivo(in_path, out_path, args.model, delay=args.delay)


if __name__ == "__main__":
    main()

