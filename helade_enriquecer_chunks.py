#!/usr/bin/env python3
"""
Enriquece um JSONL de chunks com metadados usando um LLM via Ollama,
processando UM CHUNK POR VEZ e UM CAMPO POR VEZ.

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
      --in helade_normalized.jsonl \
      --out helade_enriched.jsonl \
      --model qwen2.5:7b-instruct
"""

import argparse
import json
import time
from pathlib import Path

import requests

# Limite de caracteres do texto enviado ao modelo para ANÁLISE.
# O texto completo continua no output.
MAX_CHARS_FOR_ANALYSIS = 6000

OLLAMA_URL = "http://localhost:11434/api/chat"

# Prompt de sistema curto, genérico
SYSTEM_PROMPT = """
Você é um assistente especializado em extrair metadados de textos de
mitologia grega, literatura clássica, filosofia antiga e comentários modernos.

Você DEVE SEMPRE responder com UM ÚNICO OBJETO JSON VÁLIDO e NENHUM TEXTO EXTRA.
Nunca explique o que está fazendo.
""".strip()


# Especificação de cada campo a ser gerado
FIELD_SPECS = [
    {
        "name": "title",
        "kind": "string",
        "instruction": (
            "A partir do texto e do nome do arquivo de origem, infira o título da obra "
            "em português (curto, sem subtítulo longo). Se não tiver certeza, "
            "gere o título mais plausível possível."
        ),
    },
    {
        "name": "author",
        "kind": "string",
        "instruction": (
            "Identifique o autor clássico ou moderno associado ao texto, como por exemplo: "
            "Homero, Hesíodo, Platão, Eurípides, Sófocles, Esquilo, Aristófanes, Heródoto, "
            "Tucídides, ou um autor moderno (sobrenome e nome). Se não tiver certeza, "
            "escolha a opção mais plausível."
        ),
    },
    {
        "name": "category",
        "kind": "string",
        "instruction": (
            "Classifique o chunk em UMA das seguintes categorias (escolha apenas uma): "
            "\"mitologia grega\", \"filosofia antiga\", \"épica grega\", \"tragédia grega\", "
            "\"comédia grega\", \"historiografia\", \"lírica\", \"religião antiga\", "
            "\"genealogia dos deuses\", \"heróis e ciclos heroicos\", \"rituais e práticas\", "
            "\"descrição narrativa\", \"comentário moderno\", \"outros\". "
            "Retorne apenas o nome da categoria escolhida."
        ),
    },
    {
        "name": "language",
        "kind": "string",
        "instruction": (
            "Detecte o idioma predominante do texto. Retorne exatamente um destes códigos: "
            "\"pt-BR\", \"pt-PT\", \"en\", \"es\", \"fr\"."
        ),
    },
    {
        "name": "entities",
        "kind": "list",
        "instruction": (
            "Liste nomes próprios de personagens, deuses, figuras mitológicas ou autores "
            "importantes mencionados no texto (sem repetições), como por exemplo Zeus, "
            "Atena, Aquiles, Helena, Orfeu, Homero. Retorne uma lista de strings."
        ),
    },
    {
        "name": "summary",
        "kind": "string",
        "instruction": (
            "Escreva um resumo com 1 ou 2 frases, específico e factual, que capture o "
            "conteúdo principal deste chunk."
        ),
    },
    {
        "name": "keywords",
        "kind": "list",
        "instruction": (
            "Gere de 3 a 8 palavras-chave relevantes ao conteúdo do texto, priorizando "
            "nomes próprios, conceitos, episódios míticos, lugares e temas como "
            "sacrifício, guerra, justiça, vingança, genealogia, amor, hospitalidade, etc. "
            "Retorne uma lista de strings."
        ),
    },
    {
        "name": "microtag",
        "kind": "string",
        "instruction": (
            "Gere uma microtag curta em português que descreva o tipo de conteúdo, por exemplo: "
            "\"sobre um deus\", \"sobre um herói\", \"sobre genealogia\", "
            "\"sobre um diálogo filosófico\", \"sobre narrativa mítica\", "
            "\"comentário moderno\", etc."
        ),
    },
    {
        "name": "highlights",
        "kind": "list",
        "instruction": (
            "Selecione de 1 a 3 frases importantes EXTRAÍDAS literalmente do texto "
            "(sem alterar a redação). Retorne uma lista de strings com essas frases."
        ),
    },
]


def preparar_registro_para_modelo(rec: dict) -> dict:
    """
    Cria uma versão do registro para enviar ao modelo,
    truncando o texto se for muito grande para análise.
    O texto completo permanece no registro original.
    """
    rec_for_model = {
        "text": rec.get("text", "") or "",
        "source": rec.get("source"),
        "chunk_id": rec.get("chunk_id"),
    }

    text = rec_for_model["text"]
    if text and len(text) > MAX_CHARS_FOR_ANALYSIS:
        rec_for_model["text"] = text[:MAX_CHARS_FOR_ANALYSIS]

    return rec_for_model


def montar_prompt_campo(rec_for_model: dict, field_spec: dict) -> str:
    """
    Monta o conteúdo da mensagem de usuário para um campo específico.
    """
    name = field_spec["name"]
    kind = field_spec["kind"]
    instruction = field_spec["instruction"]

    if kind == "string":
        example = {name: "exemplo"}
    else:  # list
        example = {name: ["exemplo1", "exemplo2"]}

    user_content = (
        "Você receberá um JSON com o texto de um chunk e o nome do arquivo de origem.\n\n"
        "JSON do chunk:\n"
        f"{json.dumps(rec_for_model, ensure_ascii=False)}\n\n"
        "Sua tarefa nesta etapa é gerar APENAS o seguinte campo de metadado:\n"
        f"- Campo: \"{name}\"\n\n"
        f"Instrução específica para o campo:\n{instruction}\n\n"
        "Formato da resposta:\n"
        f"Retorne APENAS um objeto JSON válido com UMA única chave "
        f"\"{name}\", sem texto extra, por exemplo:\n"
        f"{json.dumps(example, ensure_ascii=False)}\n\n"
        "NÃO inclua comentários, explicações, Markdown ou múltiplos objetos. "
        "A resposta deve começar com { e terminar com }."
    )

    return user_content


def chamar_ollama_campo(model: str, rec: dict, field_spec: dict) -> tuple:
    """
    Chama o Ollama para extrair UM campo.
    Retorna (valor_do_campo, erro_ou_None).
    Se houver erro, valor_do_campo será None.
    """
    rec_for_model = preparar_registro_para_modelo(rec)
    user_content = montar_prompt_campo(rec_for_model, field_spec)
    name = field_spec["name"]
    kind = field_spec["kind"]

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ],
        "stream": False,
        "options": {
            "temperature": 0.1,
            "top_p": 0.9,
            "num_predict": 256,
        },
    }

    try:
        resp = requests.post(OLLAMA_URL, json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
    except Exception as e:
        return None, f"Erro HTTP/Ollama ao extrair {name}: {e}"

    content = data.get("message", {}).get("content", "")
    content = content.strip()

    # limpar possíveis blocos ```json ... ```
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        obj = json.loads(content)
    except json.JSONDecodeError as e:
        return None, f"JSON inválido na resposta do modelo para {name}: {e}. Saída bruta: {content[:200]!r}"

    if name not in obj:
        return None, f"Campo '{name}' ausente na resposta do modelo. Objeto: {obj}"

    value = obj[name]

    # Normalizações básicas de tipo
    if kind == "string":
        if isinstance(value, list):
            # junta lista em string, se vier assim
            value = "; ".join(str(v) for v in value)
        else:
            value = str(value)
    elif kind == "list":
        if isinstance(value, str):
            # tenta separar por ponto e vírgula ou vírgulas
            parts = [p.strip() for p in value.replace(";", ",").split(",")]
            value = [p for p in parts if p]
        elif isinstance(value, list):
            value = [str(v) for v in value if str(v).strip()]
        else:
            value = [str(value)]

    return value, None


def iter_registros_jsonl(in_path: Path):
    """
    Itera sobre um JSONL de forma robusta:
    - ignora linhas vazias
    - remove BOM (\\ufeff) se existir
    - evita tentar json.loads em lixo evidente
    """
    with in_path.open("r", encoding="utf-8") as fin:
        for lineno, raw_line in enumerate(fin, 1):
            line = raw_line.lstrip("\ufeff").strip()
            if not line:
                continue
            if not line.startswith("{"):
                print(
                    f"[AVISO] Linha física {lineno}: não começa com '{{', pulando. "
                    f"Conteúdo: {repr(line[:80])}"
                )
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError as e:
                print(
                    f"[AVISO] Linha física {lineno}: JSON inválido ({e}), pulando. "
                    f"Trecho: {repr(line[:120])}"
                )
                continue
            yield lineno, rec


def enriquecer_registro(model: str, rec: dict, delay: float = 0.0) -> dict:
    """
    Enriquece um único registro, campo por campo.
    Não levanta exceção: em caso de erro por campo, grava <campo>_error.
    """
    enriched = rec.copy()

    for field_spec in FIELD_SPECS:
        name = field_spec["name"]
        value, err = chamar_ollama_campo(model, rec, field_spec)
        if err is not None:
            enriched[f"{name}_error"] = err
        else:
            enriched[name] = value

        if delay > 0:
            time.sleep(delay)

    return enriched


def processar_arquivo(in_path: Path, out_path: Path,
                      model: str, delay: float = 0.0):
    """
    Lê o JSONL de entrada, enriquece registro a registro e grava um novo JSONL.
    """
    total_linhas_fisicas = 0
    total_registros = 0

    with out_path.open("w", encoding="utf-8") as fout:
        for lineno, rec in iter_registros_jsonl(in_path):
            total_linhas_fisicas = lineno
            total_registros += 1

            try:
                enriched = enriquecer_registro(model, rec, delay=delay)
            except Exception as e:
                enriched = rec.copy()
                enriched["enrichment_error"] = f"Erro inesperado ao enriquecer registro: {e}"

            fout.write(json.dumps(enriched, ensure_ascii=False) + "\n")

            if total_registros % 10 == 0:
                print(
                    f"{total_registros} registros processados. "
                    f"Última linha física: {lineno}"
                )

    print("\nResumo do processamento")
    print(f"- Linhas físicas lidas: {total_linhas_fisicas}")
    print(f"- Registros válidos processados: {total_registros}")
    print(f"Saída: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--in", dest="input_path", required=True,
                        help="JSONL de entrada")
    parser.add_argument("--out", dest="output_path", required=True,
                        help="JSONL de saída enriquecido")
    parser.add_argument("--model", dest="model", required=True,
                        help="Nome do modelo no Ollama (ex.: qwen2.5:7b-instruct)")
    parser.add_argument("--delay", type=float, default=0.0,
                        help="Delay (segundos) entre chamadas de CAMPO, opcional")
    args = parser.parse_args()

    in_path = Path(args.input_path)
    out_path = Path(args.output_path)

    if not in_path.exists():
        raise SystemExit(f"Arquivo de entrada não existe: {in_path}")

    print(f"Enriquecendo {in_path} -> {out_path} usando modelo {args.model}")
    processar_arquivo(in_path, out_path, args.model, delay=args.delay)


if __name__ == "__main__":
    main()
