"""Tool provider factories for multi-agent research and editorial crews."""

import os
from crewai_tools import SerperDevTool, YoutubeChannelSearchTool
from adk_patterns.runtime.env_config import get_runtime_settings


class CrewToolRegistry:
    """Initializes external search tools required by autonomous research agents."""

    @staticmethod
    def build_youtube_channel_tool(channel_handle: str = "@GoogleCloudTech") -> YoutubeChannelSearchTool:
        return YoutubeChannelSearchTool(youtube_channel_handle=channel_handle)

    @staticmethod
    def build_web_search_tool() -> SerperDevTool:
        cfg = get_runtime_settings()
        if cfg.serper_api_key:
            os.environ["SERPER_API_KEY"] = cfg.serper_api_key
        return SerperDevTool()
