"""Autonomous real-time news research and briefing multi-agent crew powered by Gemini Flash."""

from crewai import Agent, Crew, Process, Task
from langchain_google_genai import ChatGoogleGenerativeAI

from adk_patterns.agents.multiagent_crews.tool_providers import CrewToolRegistry
from adk_patterns.runtime.env_config import get_runtime_settings


class AutonomousNewsBriefingOrchestrator:
    """Pairs a live web intelligence researcher with an executive technology journalist."""

    def __init__(self) -> None:
        cfg = get_runtime_settings()
        self._search_tool = CrewToolRegistry.build_web_search_tool()
        self._llm = ChatGoogleGenerativeAI(
            model=cfg.default_flash_model,
            temperature=0.5,
            google_api_key=cfg.gemini_api_key,
        )

    def run_briefing(self, domain_topic: str, output_markdown: str = "industry_briefing.md") -> str:
        investigator = Agent(
            role="Lead Technology Trend Investigator",
            goal="Analyze emerging developments, risks, and adoption patterns in {topic}.",
            backstory=(
                "Monitors enterprise AI research, cloud platforms, and production case studies "
                "to separate durable capabilities from hype."
            ),
            tools=[self._search_tool],
            llm=self._llm,
            verbose=True,
            memory=True,
            allow_delegation=True,
        )

        correspondent = Agent(
            role="Executive Technology Correspondent",
            goal="Produce an accessible, structured industry briefing on {topic}.",
            backstory=(
                "Crafts executive-level technology articles highlighting architectural value, "
                "operational impact, and forward-looking implications."
            ),
            tools=[self._search_tool],
            llm=self._llm,
            verbose=True,
            memory=True,
            allow_delegation=False,
        )

        investigation_task = Task(
            description=(
                "Investigate recent breakthroughs in {topic}. Evaluate strategic advantages, "
                "deployment constraints, and enterprise market opportunities."
            ),
            expected_output="A three-part analytical intelligence memo on {topic}.",
            tools=[self._search_tool],
            agent=investigator,
        )

        publication_task = Task(
            description=(
                "Compose a four-section markdown briefing on {topic} detailing real-world impact "
                "and architectural readiness."
            ),
            expected_output="A clean four-section markdown article summarizing {topic} advancements.",
            tools=[self._search_tool],
            agent=correspondent,
            async_execution=False,
            output_file=output_markdown,
        )

        crew = Crew(
            agents=[investigator, correspondent],
            tasks=[investigation_task, publication_task],
            process=Process.sequential,
        )
        return str(crew.kickoff(inputs={"topic": domain_topic}))


if __name__ == "__main__":
    print(AutonomousNewsBriefingOrchestrator().run_briefing("Enterprise AI in Healthcare"))
