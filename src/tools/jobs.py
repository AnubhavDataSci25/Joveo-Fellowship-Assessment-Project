"""Model-bindable job search tool with compact content and separate evidence."""

from langchain_core.tools import BaseTool, tool

from src.schemas.search import JobQuery
from src.services.adzuna import AdzunaClient
from src.services.budget import RunBudget


def create_search_jobs_tool(
    client: AdzunaClient, *, budget: RunBudget | None = None
) -> BaseTool:
    @tool(args_schema=JobQuery, response_format="content_and_artifact")
    def search_jobs(
        title: str,
        location: str,
        country_code: str,
        page: int,
        page_size: int,
        lookback_days: int,
    ) -> tuple[str, dict]:
        """Fetch one eligible jobs search page using exactly the supplied scope."""
        query = JobQuery(
            title=title,
            location=location,
            country_code=country_code,
            page=page,
            page_size=page_size,
            lookback_days=lookback_days,
        )
        result = client.search(query, budget=budget)
        content = result.model_dump_json(exclude={"postings"}, exclude_none=True)
        return content, result.model_dump(mode="json")

    return search_jobs
