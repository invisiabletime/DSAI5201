import os
from typing import List, Any

import gradio as gr
import requests

BASE_URL = "http://localhost:8001"
LLM_NAME = "ollama"
MODEL_NAME = "llama3.1"


def format_history(history: List[dict]) -> str:
    if not history:
        return ""
    lines = []
    for item in history:
        role = item.get("role", "unknown").upper()
        content = item.get("content", "")
        lines.append(f"{role}: {content}")
    return "\n\n".join(lines)


def upload_files(files: List[Any], uploaded_names: List[str]):
    if not files:
        current_names = uploaded_names if uploaded_names else []
        return (
            "No files selected.",
            current_names,
            [[name] for name in current_names],
            gr.update(choices=["All files"] + current_names, value="All files"),
        )

    results = []
    current_names = uploaded_names[:] if uploaded_names else []

    for file_obj in files:
        file_path = file_obj.name if hasattr(file_obj, "name") else str(file_obj)
        filename = os.path.basename(file_path)

        try:
            with open(file_path, "rb") as f:
                response = requests.post(
                    f"{BASE_URL}/v1/ingest/file",
                    files={"file": (filename, f, "application/pdf")},
                    timeout=300,
                )

            if response.status_code == 200:
                results.append(f"SUCCESS: {filename} uploaded and ingested successfully.")
                if filename not in current_names:
                    current_names.append(filename)
            else:
                results.append(
                    f"FAILED: {filename} | Status Code: {response.status_code} | Response: {response.text}"
                )
        except Exception as exc:
            results.append(f"ERROR: {filename} | Exception: {exc}")

    table_data = [[name] for name in current_names]
    dropdown_choices = ["All files"] + current_names

    return (
        "\n".join(results),
        current_names,
        table_data,
        gr.update(choices=dropdown_choices, value="All files"),
    )


def mode_description(mode: str):
    descriptions = {
        "RAG": "Get contextualized answers from selected files.",
        "Search": "Search the uploaded documents for relevant information.",
        "Basic": "Ask direct questions in a basic QA style.",
        "Summarize": "Generate concise summaries of document content.",
    }
    return descriptions.get(mode, "Get contextualized answers from selected files.")


def ask_question(
    mode: str,
    question: str,
    selected_file: str,
    top_k: int,
    temperature: float,
    history: List[dict],
):
    if not question.strip():
        history_text = format_history(history or [])
        return history or [], history_text, "Please enter a question.", ""

    system_prompt_map = {
        "RAG": (
            "Answer based on the uploaded academic papers. "
            "Use retrieved context and provide a concise but informative answer."
        ),
        "Search": (
            "Search the uploaded academic papers and return the most relevant findings."
        ),
        "Basic": (
            "Provide a direct answer in a simple QA style."
        ),
        "Summarize": (
            "Summarize the relevant academic content clearly and briefly."
        ),
    }

    system_prompt = system_prompt_map.get(mode, system_prompt_map["RAG"])

    user_message = question
    if selected_file and selected_file != "All files":
        user_message = f"Focus on this file if relevant: {selected_file}\n\nQuestion: {question}"

    payload = {
        "model": "default",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ],
        "use_context": mode in ["RAG", "Search", "Summarize"],
        "include_sources": mode in ["RAG", "Search", "Summarize"],
        "temperature": temperature,
    }

    try:
        response = requests.post(
            f"{BASE_URL}/v1/chat/completions",
            json=payload,
            timeout=300,
        )
        response.raise_for_status()
        data = response.json()

        answer = "No answer returned."
        sources_text = ""

        if "choices" in data and data["choices"]:
            answer = data["choices"][0]["message"]["content"]

        if mode == "Basic":
            sources_text = "Source display is disabled in Basic mode."
        elif "sources" in data and data["sources"]:
            formatted_sources = []
            for idx, source in enumerate(data["sources"][:top_k], start=1):
                document_name = source.get("document", "Unknown document")
                page = source.get("page_label", source.get("page", "Unknown page"))
                score = source.get("score", "N/A")
                text = source.get("text", "")

                snippet = text[:350].replace("\n", " ")
                formatted_sources.append(
                    f"Source [{idx}]\n"
                    f"Document: {document_name}\n"
                    f"Page: {page}\n"
                    f"Score: {score}\n"
                    f"Snippet: {snippet}\n"
                )
            sources_text = "\n\n".join(formatted_sources)
        else:
            sources_text = "No source information returned."

        updated_history = (history or []) + [
            {"role": "user", "content": f"[{mode}] {question}"},
            {"role": "assistant", "content": answer},
        ]

        return updated_history, format_history(updated_history), answer, sources_text

    except Exception as exc:
        error_message = f"Request failed: {exc}"
        updated_history = (history or []) + [
            {"role": "user", "content": f"[{mode}] {question}"},
            {"role": "assistant", "content": error_message},
        ]
        return updated_history, format_history(updated_history), error_message, ""


def clear_chat():
    return [], "", "", ""


with gr.Blocks(title="PrivateGPT Academic Paper Assistant", theme=gr.themes.Soft()) as demo:
    uploaded_files_state = gr.State([])
    history_state = gr.State([])

    gr.Markdown("# PRIVATE GPT")

    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### Mode")

            mode_selector = gr.Radio(
                choices=["RAG", "Search", "Basic", "Summarize"],
                value="RAG",
                label="",
                interactive=True,
            )

            mode_hint = gr.Textbox(
                value="Get contextualized answers from selected files.",
                label="",
                interactive=False,
                lines=2,
            )

            file_input = gr.File(
                file_count="multiple",
                file_types=[".pdf"],
                label="Upload File(s)"
            )

            upload_button = gr.Button("Upload File(s)")
            upload_status = gr.Textbox(label="Upload Status", lines=8)

            gr.Markdown("### Ingested Files")
            ingested_files = gr.Dataframe(
                headers=["File name"],
                datatype=["str"],
                row_count=5,
                column_count=(1, "fixed"),
                interactive=False,
                value=[],
                label=""
            )

            selected_file = gr.Dropdown(
                choices=["All files"],
                value="All files",
                label="Selected for Query"
            )

            gr.Markdown("### Advanced Settings")
            top_k = gr.Slider(
                minimum=1,
                maximum=10,
                value=3,
                step=1,
                label="Top-K Sources"
            )
            temperature = gr.Slider(
                minimum=0.0,
                maximum=1.0,
                value=0.2,
                step=0.1,
                label="Temperature"
            )

        with gr.Column(scale=2):
            gr.Markdown(
                f"""
                <div style="
                    display:inline-flex;
                    align-items:center;
                    gap:8px;
                    padding:6px 12px;
                    border:1px solid #d9e1ec;
                    border-radius:8px;
                    background:#f7f9fc;
                    color:#64748b;
                    font-size:14px;
                    font-weight:500;
                    margin-bottom:12px;
                ">
                    <span style="font-size:13px;">💬</span>
                    <span>LLM: {LLM_NAME} | Model: {MODEL_NAME}</span>
                </div>
                """
            )

            conversation_box = gr.Textbox(
                label="Conversation History",
                lines=18,
                interactive=False
            )

            question_box = gr.Textbox(
                label="Type a message",
                placeholder="Example: What is the difference between ReAct and Toolformer?"
            )

            with gr.Row():
                submit_button = gr.Button("Submit")
                clear_button = gr.Button("Clear")

            answer_box = gr.Textbox(
                label="Generated Answer",
                lines=8
            )

            gr.Markdown("### Sources Attribution Panel")
            sources_box = gr.Textbox(
                label="Retrieved Source Chunks",
                lines=16
            )

    mode_selector.change(
        fn=mode_description,
        inputs=[mode_selector],
        outputs=[mode_hint]
    )

    upload_button.click(
        fn=upload_files,
        inputs=[file_input, uploaded_files_state],
        outputs=[upload_status, uploaded_files_state, ingested_files, selected_file]
    )

    submit_button.click(
        fn=ask_question,
        inputs=[mode_selector, question_box, selected_file, top_k, temperature, history_state],
        outputs=[history_state, conversation_box, answer_box, sources_box]
    )

    clear_button.click(
        fn=clear_chat,
        inputs=[],
        outputs=[history_state, conversation_box, answer_box, sources_box]
    )

demo.launch(server_name="127.0.0.1", server_port=7861)