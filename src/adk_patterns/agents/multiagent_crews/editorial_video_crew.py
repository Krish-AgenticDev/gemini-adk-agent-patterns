"""Sequential multi-agent workflow transforming video channel research into technical articles."""

from crewai import Agent, Crew, Process, Task
from langchain_google_genai import ChatGoogleGenerativeAI

from adk_patterns.agents.multiagent_crews.tool_providers import CrewToolRegistry
from adk_patterns.runtime.env_config import get_runtime_settings


class VideoEditorialCrewOrchestrator:
    """Coordinates a video analyst agent and a technical editor agent sequentially."""

    def __init__(self, channel_handle: str = "@GoogleCloudTech") -> None:
        cfg = get_runtime_settings()
        self._tool = CrewToolRegistry.build_youtube_channel_tool(channel_handle)
        self._llm = ChatGoogleGenerativeAI(
            model=cfg.default_flash_model,
            temperature=0.4,
            google_api_key=cfg.gemini_api_key,
        )

    def execute(self, topic_name: str, output_markdown: str = "editorial_brief.md") -> str:
        analyst = Agent(
            role="Technical Video Intelligence Analyst",
            goal="Locate and extract authoritative engineering insights on {topic}.",
            backstory=(
                "Specializes in distilling architectural talks on machine learning, "
                "cloud infrastructure, and applied generative AI."
            ),
            tools=[self._tool],
            llm=self._llm,
            verbose=True,
            memory=True,
            allow_delegation=True,
        )

        editor = Agent(
            role="Principal Technical Editor",
            goal="Author a clear, structured engineering briefing covering {topic}.",
            backstory=(
                "Transforms dense technical findings into crisp, developer-ready documentation "
                "focused on practical trade-offs."
            ),
            tools=[self._tool],
            llm=self._llm,
            verbose=True,
            memory=True,
            allow_delegation=False,
        )

        discovery_task = Task(
            description="Search the target video catalog for {topic} and synthesize key technical points.",
            expected_output="A structured three-section research brief summarizing core engineering insights on {topic}.",
            tools=[self._tool],
            agent=analyst,
        )

        drafting_task = Task(
            description="Draft a polished markdown engineering post on {topic} grounded in the research brief.",
            expected_output="A publication-ready markdown briefing covering {topic}.",
            tools=[self._tool],
            agent=editor,
            async_execution=False,
            output_file=output_markdown,
        )

        crew = Crew(
            agents=[analyst, editor],
            tasks=[discovery_task, drafting_task],
            process=Process.sequential,
            memory=True,
            cache=True,
            max_rpm=60,
            share_crew=True,
        )
        return str(crew.kickoff(inputs={"topic": topic_name}))


if __name__ == "__main__":
    orchestrator = VideoEditorialCrewOrchestrator()
    print(orchestrator.execute("Gemini Multimodal Agent Architectures"))
