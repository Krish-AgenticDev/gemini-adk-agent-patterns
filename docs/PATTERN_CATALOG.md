# Google Gemini ADK Agent Patterns — Pattern Catalog

This catalog documents the ten modular agent blueprints implemented under `src/adk_patterns/agents/`.

| # | Package | Agent Classes | Core Capability |
| :--- | :--- | :--- | :--- |
| 01 | `conversational_memory` | `DirectSynthesisAgent`, `StatefulStreamingDialogueAgent`, `MultimodalVisualInspectorAgent` | Single-turn reasoning, streaming multi-turn memory, and visual inspection |
| 02 | `document_rag` | `FaissCorpusIndexer`, `DocumentGroundedQaAgent` | Multi-PDF ingestion, chunking, FAISS persistence, and grounded QA |
| 03 | `gemma_retrieval` | `DirectoryFaissBuilder`, `GemmaContextSynthesisAgent` | Directory-wide PDF vectorization paired with Groq/Gemma synthesis |
| 04 | `invoice_intelligence` | `MultilingualInvoiceAgent` | Multimodal vision extraction for international invoices and receipts |
| 05 | `nutrition_vision` | `DietaryVisionAgent` | Meal image recognition and per-item caloric estimation |
| 06 | `talent_ats` | `VisualResumeEvaluatorAgent`, `StructuredJsonAtsAgent` | Rasterized PDF vision evaluation and JSON-structured ATS scoring |
| 07 | `nl2sql_analytics` | `AcademicDatabaseSeeder`, `NaturalLanguageSqlAgent` | English-to-SQLite query translation and live execution |
| 08 | `video_transcript` | `YoutubeTranscriptAgent` | Closed-caption extraction and concise executive summarization |
| 09 | `multiagent_crews` | `VideoEditorialCrewOrchestrator`, `AutonomousNewsBriefingOrchestrator` | Sequential multi-agent research and editorial workflows via CrewAI |
| 10 | `model_tuning` | `GeminiCapabilityExplorer`, `GemmaQLoraTrainer` | Gemini model variant benchmarks and 4-bit QLoRA Gemma fine-tuning |
