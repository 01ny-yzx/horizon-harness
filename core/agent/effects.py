"""Project successful tool results into task history, document context and memory."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from core.agent.capabilities import _record_successful_file_write_evidence
from core.memory_mutation_policy import MEMORY_MUTATION_TOOLS
from core.state import TaskState

if TYPE_CHECKING:
    from core.loop import AgentLoop


MEMORY_TYPE_BY_SAVE_UPDATE_TOOL = {
    "remember_user_preference": "user_preference",
    "remember_stable_fact": "stable_fact",
    "remember_project_summary": "project_summary",
    "remember_project_instruction": "project_instruction",
    "update_stable_fact": "stable_fact",
    "update_project_instruction": "project_instruction",
}


def _matches_to_chunks(matches: list[Any]) -> list[dict[str, Any]]:
    """Convert vector search matches into prompt-friendly chunk-like items."""

    chunks = []
    for item in matches:
        if not isinstance(item, dict):
            continue
        chunks.append(
            {
                "chunk_id": item.get("chunk_id", ""),
                "document_id": item.get("document_id", ""),
                "file_name": item.get("file_name", ""),
                "path": item.get("path", ""),
                "heading": item.get("heading", ""),
                "text": item.get("chunk_preview", ""),
            }
        )
    return chunks


def _record_search(
    agent: AgentLoop,
    task_state: TaskState,
    tool_name: str,
    arguments: dict[str, Any],
    data: dict[str, Any],
) -> None:
    if tool_name == "load_documents_from_directory":
        documents = data.get("documents", [])
        if isinstance(documents, list):
            for item in documents:
                if isinstance(item, dict):
                    task_state.record_loaded_document(item)

    if tool_name == "search_document_chunks":
        chunks = data.get("chunks", [])
        if isinstance(chunks, list):
            valid_chunks = [chunk for chunk in chunks if isinstance(chunk, dict)]
            task_state.record_retrieved_chunks(valid_chunks)
            agent.memory.add_chunk_note(agent.document_store.format_chunks_for_prompt(chunks))
            if task_state.task_profile and getattr(task_state.task_profile, "needs_rag", False):
                evidence, low, enough, reason = agent.rag_engine.filter_evidence(
                    agent.rag_engine.rerank_matches(
                        [chunk for chunk in chunks if isinstance(chunk, dict)],
                        str(
                            arguments.get("keyword")
                            or task_state.task_profile.rag_query
                            or task_state.user_goal
                        ),
                    )
                )
                task_state.record_rag_retrieval(
                    query=str(
                        arguments.get("keyword") or task_state.task_profile.rag_query or task_state.user_goal
                    ),
                    mode="keyword",
                    matches=evidence,
                    low_relevance_chunks=low,
                    enough_evidence=enough,
                    evidence_reason=reason,
                )
                agent._add_rag_context_from_evidence(evidence)
                agent._add_fused_context(
                    task_state,
                    {"evidence_chunks": evidence, "low_relevance_chunks": low, "enough_evidence": enough},
                )

    if tool_name == "get_chunk":
        if data.get("chunk_id"):
            task_state.record_retrieved_chunks([data])
            agent.memory.add_chunk_note(agent.document_store.format_chunks_for_prompt([data]))


def _record_vector_search(
    agent: AgentLoop,
    task_state: TaskState,
    tool_name: str,
    arguments: dict[str, Any],
    data: dict[str, Any],
) -> None:
    if tool_name == "semantic_search_chunks":
        matches = data.get("matches", [])
        if isinstance(matches, list):
            task_state.semantic_search_used = True
            valid_matches = [match for match in matches if isinstance(match, dict)]
            task_state.record_retrieved_chunks(valid_matches)
            agent.memory.add_vector_note(
                agent.document_store.format_chunks_for_prompt(_matches_to_chunks(matches))
            )
            if task_state.task_profile and getattr(task_state.task_profile, "needs_rag", False):
                evidence, low, enough, reason = agent.rag_engine.filter_evidence(
                    agent.rag_engine.rerank_matches(
                        [match for match in matches if isinstance(match, dict)],
                        str(
                            arguments.get("query")
                            or task_state.task_profile.rag_query
                            or task_state.user_goal
                        ),
                    )
                )
                task_state.record_rag_retrieval(
                    query=str(
                        arguments.get("query") or task_state.task_profile.rag_query or task_state.user_goal
                    ),
                    mode="semantic",
                    matches=evidence,
                    low_relevance_chunks=low,
                    enough_evidence=enough,
                    evidence_reason=reason,
                )
                agent._add_rag_context_from_evidence(evidence)
                agent._add_fused_context(
                    task_state,
                    {"evidence_chunks": evidence, "low_relevance_chunks": low, "enough_evidence": enough},
                )

    if tool_name == "hybrid_search_chunks":
        matches = data.get("matches", [])
        if isinstance(matches, list):
            task_state.semantic_search_used = bool(data.get("semantic_available"))
            task_state.semantic_search_degraded = not bool(data.get("semantic_available"))
            valid_matches = [match for match in matches if isinstance(match, dict)]
            task_state.record_retrieved_chunks(valid_matches)
            agent.memory.add_vector_note(
                agent.document_store.format_chunks_for_prompt(_matches_to_chunks(matches))
            )
            if task_state.task_profile and getattr(task_state.task_profile, "needs_rag", False):
                query = str(
                    arguments.get("query") or task_state.task_profile.rag_query or task_state.user_goal
                )
                rewrite = agent.rag_engine.rewrite_query(query)
                evidence, low, enough, reason = agent.rag_engine.filter_evidence(
                    agent.rag_engine.rerank_matches(
                        [match for match in matches if isinstance(match, dict)], query
                    )
                )
                task_state.record_rag_retrieval(
                    query=query,
                    mode="hybrid",
                    matches=evidence,
                    degraded=not bool(data.get("semantic_available")),
                    degraded_reason=str(data.get("fallback_reason", "")),
                    rewritten_query=str(rewrite.get("rewritten_query", "")),
                    generated_queries=[query],
                    low_relevance_chunks=low,
                    enough_evidence=enough,
                    evidence_reason=reason,
                )
                agent._add_rag_context_from_evidence(evidence)
                agent._add_fused_context(
                    task_state,
                    {"evidence_chunks": evidence, "low_relevance_chunks": low, "enough_evidence": enough},
                )


def _record_rag(
    agent: AgentLoop,
    task_state: TaskState,
    tool_name: str,
    arguments: dict[str, Any],
    data: dict[str, Any],
) -> None:
    if tool_name == "rag_query":
        matches = data.get("evidence_chunks", data.get("matches", []))
        if isinstance(matches, list):
            valid_matches = [match for match in matches if isinstance(match, dict)]
            task_state.semantic_search_used = data.get("mode") in {"semantic", "hybrid"} and not bool(
                data.get("degraded")
            )
            task_state.semantic_search_degraded = bool(data.get("degraded"))
            task_state.record_rag_retrieval(
                query=str(data.get("query") or arguments.get("query") or task_state.user_goal),
                mode=str(data.get("mode") or arguments.get("mode") or "hybrid"),
                matches=valid_matches,
                degraded=bool(data.get("degraded")),
                degraded_reason=str(data.get("degraded_reason", "")),
                rewritten_query=str(data.get("rewritten_query", "")),
                generated_queries=[str(item) for item in data.get("generated_queries", []) if item],
                low_relevance_chunks=[
                    item for item in data.get("low_relevance_chunks", []) if isinstance(item, dict)
                ],
                enough_evidence=bool(data.get("enough_evidence")),
                evidence_reason=str(data.get("evidence_reason", "")),
            )
            diagnostics = data.get("retrieval_diagnostics", {})
            if diagnostics:
                agent.memory.add_system_note(
                    "RAG diagnostics summary: "
                    f"rewritten_query={diagnostics.get('rewritten_query', '')}; "
                    f"generated_queries={diagnostics.get('generated_queries', [])}; "
                    f"evidence_count={diagnostics.get('evidence_count', 0)}; "
                    f"low_relevance_count={diagnostics.get('low_relevance_count', 0)}",
                    note_type="rag_diagnostics",
                )
            agent._add_rag_context_from_evidence([match for match in matches if isinstance(match, dict)])
            agent._add_fused_context(task_state, data)

    if tool_name == "clear_rag_context":
        agent.memory.add_rag_context_note("")
        task_state.rag_context_ready = False


def _record_change(
    agent: AgentLoop,
    task_state: TaskState,
    tool_name: str,
    arguments: dict[str, Any],
    data: dict[str, Any],
    observation: dict[str, Any],
) -> None:
    if tool_name in {"replace_in_file", "write_file"}:
        path = str(data.get("path") or arguments.get("path", ""))
        _record_successful_file_write_evidence(
            task_state,
            tool_name=tool_name,
            tool_call_id=str(observation.get("provider_call_id") or observation.get("call_id") or ""),
            data=data,
            success=observation.get("success") is True,
            content_bytes=data.get("content_bytes") or 0,
            content_hash=str(data.get("content_sha256") or ""),
        )
        if task_state.task_profile and getattr(task_state.task_profile, "needs_file_output", False):
            task_state.record_file_output(observation)
            task_state.record_output_file(task_state.file_output_result or data)
        if task_state.task_type == "coding" or (
            task_state.task_profile and getattr(task_state.task_profile, "is_coding_task", False)
        ):
            task_state.record_modified_file(path)
        task_state.mark_step_completed("decide_change", "A concrete edit was selected.")
        task_state.mark_step_completed("write_output_file", "Requested file output was written.")

    if agent._should_record_validation(task_state, tool_name):
        task_state.record_validation(tool_name, observation)

    if tool_name == "git_is_repo" and data.get("is_repo") and data.get("repo_root"):
        task_state.git_repo_root = str(data["repo_root"])

    if tool_name == "git_status":
        if not task_state.git_status_before:
            task_state.git_status_before = data
        task_state.git_status_after = data

    if tool_name in {"git_diff", "git_diff_summary"}:
        task_state.reviewed_diff = True
        if tool_name == "git_diff_summary":
            task_state.git_diff_summary = str(data.get("summary", ""))
        else:
            task_state.git_diff_summary = str(data.get("diff", ""))[:2_000]

    if tool_name == "git_commit":
        if data.get("suggested_message"):
            task_state.suggested_commit_message = str(data["suggested_message"])
        elif data.get("message"):
            task_state.suggested_commit_message = str(data["message"])

    if tool_name in MEMORY_MUTATION_TOOLS:
        task_state.metadata["memory_mutation_succeeded"] = True
        if tool_name in MEMORY_TYPE_BY_SAVE_UPDATE_TOOL:
            task_state.memory_saved = True
            memory_type = MEMORY_TYPE_BY_SAVE_UPDATE_TOOL[tool_name]
            if memory_type not in task_state.saved_memory_types:
                task_state.saved_memory_types.append(memory_type)


def record_side_effects(
    agent: AgentLoop,
    task_state: TaskState,
    tool_name: str,
    arguments: Any,
    observation: dict[str, Any],
) -> None:
    """Record execution facts, modified files, validation, and Git safety state."""

    if not isinstance(arguments, dict):
        arguments = {}

    data = observation.get("data", {})
    data = data if isinstance(data, dict) else {}

    if tool_name == "web_search":
        query = str(data.get("query") or arguments.get("query") or "")
        task_state.record_research_query(query)

    if tool_name in {
        "fetch_url",
        "browser_extract_text",
        "browser_screenshot",
        "browser_list_links",
        "browser_click_and_extract",
    }:
        task_state.record_fetched_url(str(data.get("url") or arguments.get("url") or ""))
    if tool_name in {"search_document_chunks", "get_chunk", "load_documents_from_directory"}:
        _record_search(agent, task_state, tool_name, arguments, data)
    elif tool_name in {"semantic_search_chunks", "hybrid_search_chunks"}:
        _record_vector_search(agent, task_state, tool_name, arguments, data)
    elif tool_name in {"rag_query", "clear_rag_context"}:
        _record_rag(agent, task_state, tool_name, arguments, data)
    _record_change(agent, task_state, tool_name, arguments, data, observation)
    if tool_name in {
        "load_document",
        "load_documents_from_directory",
        "list_documents",
        "find_documents",
        "remove_document",
        "clear_documents",
        "list_chunks",
        "get_chunk",
        "search_document_chunks",
        "clear_chunks",
        "rebuild_chunks_for_document",
        "get_embedding_status",
        "embed_chunk",
        "embed_document_chunks",
        "embed_all_chunks",
        "semantic_search_chunks",
        "hybrid_search_chunks",
        "rag_query",
        "get_rag_status",
        "clear_rag_context",
        "list_vectors",
        "clear_vectors",
    }:
        agent.memory.add_document_note(agent.document_store.format_for_prompt())
