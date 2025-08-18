import os
import json
from pathlib import Path

from dotenv import dotenv_values

from agno.agent import Agent
from agno.models.groq import Groq

from agno.tools.file import FileTools
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.tools.yfinance import YFinanceTools
from agno.tools.openweather import OpenWeatherTools


# ===== Environment / API Keys =====
env_values = dotenv_values(".env")
GroqAPIKey = env_values.get("GroqAPIKey")
os.environ["GROQ_API_KEY"] = GroqAPIKey
os.environ["OPENWEATHER_API_KEY"] = env_values.get("OPENWEATHER_API_KEY")

# ===== Base Path =====
base_path = Path("C:/Users/findz/OneDrive/desktop/practice/ai_agents/test/")

# ===== File Toolkit (non-recursive) =====
file_toolkit = FileTools(
    base_dir=base_path,
    save_files=False,
    list_files=True,
    read_files=False,
    search_files=True,
)

# ===== File Agent (unchanged) =====
file_agent = Agent(
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[file_toolkit],
    instructions=[
        "You are a file assistant.",
        "When calling 'list_files', always set arguments to '{}', not null.",
        "Only use FileTools.",
        "Do not go outside the base directory",
    ],
    show_tool_calls=True,
)

# ===== Web Agent (DuckDuckGo) using Groq =====
web_agent = Agent(
    name="Web Agent",
    role="Search the web for information",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[DuckDuckGoTools()],
    instructions="Always include sources",
    show_tool_calls=True,
    markdown=True,
)

# ===== Finance Agent (YFinance) using Groq =====
finance_agent = Agent(
    name="Finance Agent",
    role="Get financial data",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[YFinanceTools(
        stock_price=True,
        analyst_recommendations=True,
        company_info=True
    )],
    instructions="Use tables to display data",
    show_tool_calls=True,
    markdown=True,
)

# ===== Weather Agent (OpenWeather) using Groq =====
weather_agent = Agent(
    name="Weather Agent",
    role="Get current and forecast weather data",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[OpenWeatherTools(units="metric")],  # you can change to "metric" if preferred
    instructions="Provide concise weather summaries including temperature, humidity, and conditions.",
    show_tool_calls=True,
    markdown=True,
)

# ===== Router Agent (decides which agent to use) =====
router_agent = Agent(
    name="Router",
    role="Decide which specialized agent should handle the user's query",
    model=Groq(id="llama-3.3-70b-versatile"),
    tools=[],  # no external tools; just classification
    #instructions=[
    #    "Classify the user's input into one of: 'web', 'finance', or 'file'.",
    #    "Use 'web' for general web lookups, facts, news, 'what is', 'who is', or anything needing online sources.",
    #    "Use 'finance' for tickers (e.g., AAPL, TSLA), prices, company info, analyst recommendations.",
    #    "Use 'file' for listing/searching files by glob patterns like '*.txt', '*.csv', 'report*.pdf', etc.",
    #    "If the user clearly provides a file glob/pattern, prefer 'file'.",
    #    "Output ONLY compact JSON with keys: route, query. Example: {\"route\":\"web\",\"query\":\"...\"}",
    #    "Do not include markdown or prose—JSON only.",
    #],
    instructions=[
        "Classify the user's input into one of: 'web', 'finance', 'file', or 'weather'.",
        "Use 'web' for general web lookups, facts, news, 'what is', 'who is', etc.",
        "Use 'finance' for tickers (AAPL, TSLA), prices, company info, analyst recommendations.",
        "Use 'file' for listing/searching files by glob patterns like '*.txt', '*.csv', etc.",
        "If the user clearly provides a file glob/pattern, prefer 'file'.",
        "Use 'weather' for queries about current or forecast weather, temperature, conditions, etc.",
        "Output ONLY compact JSON with keys: route, query. Example: {\"route\":\"weather\",\"query\":\"...\"}",
        "Do not include markdown or prose—JSON only.",
    ],
    show_tool_calls=False,
    markdown=False,
)

# ===== File search via FileTools (non-recursive) =====
def run_file_search(pattern: str):
    query = f'List files matching "{pattern}" in the base directory'
    response = file_agent.run(query, allow_tool_execution=True)
    for tool_exec in (response.tools or []):
        if tool_exec.tool_name == "search_files":
            files_json = json.loads(tool_exec.result)
            print(f"\nSearch pattern: {files_json['pattern']}")
            print(f"Base directory: {files_json['base_directory']}")
            print(f"Matches found: {files_json['matches_found']}")
            print("Files:")
            for f in files_json['files']:
                print(f" - {f}")
            break
    else:
        print("No search_files tool output found.")

#def run_web_search(query: str):
#    print(f"\n[Web] {query}")
#    resp = web_agent.run(query, allow_tool_execution=True)
#    print(resp.content or resp)

def run_web_search(query: str):
    print(f"\n[Web] {query}")
    resp = web_agent.run(query, allow_tool_execution=True)

    # If the LLM provided a natural language summary, print it
    if getattr(resp, "content", None):
        print(resp.content)

    # Now extract tool results (DuckDuckGo JSON)
    for tool_exec in (resp.tools or []):
        if tool_exec.tool_name.startswith("duckduckgo"):
            try:
                results = json.loads(tool_exec.result)
            except Exception:
                results = None

            if not results:
                continue

            # DuckDuckGoTools can return a dict with "results" or a plain list
            items = []
            if isinstance(results, dict) and "results" in results:
                items = results["results"]
            elif isinstance(results, list):
                items = results

            if items:
                print("\nTop results:")
                for i, item in enumerate(items, 1):
                    title = item.get("title") or item.get("text") or "Untitled"
                    url = item.get("link") or item.get("url") or ""
                    source = item.get("source") or item.get("publisher") or ""
                    date = item.get("date") or item.get("published_date") or ""
                    meta = " — " + " | ".join(x for x in [source, date] if x) if (source or date) else ""
                    print(f"{i}. {title}{meta}")
                    if url:
                        print(f"   {url}")


def run_finance_lookup(q: str):
    print(f"\n[Finance] {q}")
    resp = finance_agent.run(q, allow_tool_execution=True)
    print(resp.content or resp)

def run_weather_lookup(q: str):
    print(f"\n[Weather] {q}")
    resp = weather_agent.run(q, allow_tool_execution=True)
    print(resp.content or resp)

# ===== Routing helpers =====
def manual_override(user_in: str):
    """Allow 'web: ...' or 'fin: ...' manual overrides; returns (route, query) or None."""
    low = user_in.lower()
    if low.startswith("web:"):
        return ("web", user_in[4:].strip())
    if low.startswith("fin:"):
        return ("finance", user_in[4:].strip())
    return None

def llm_route(user_in: str):
    """Ask router_agent to produce a JSON route."""
    prompt = (
        "User input:\n"
        f"{user_in}\n\n"
        "Decide route and return JSON."
    )
    resp = router_agent.run(prompt, allow_tool_execution=False)
    text = (resp.content or "").strip()
    try:
        decision = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            decision = json.loads(text[start:end+1])
        else:
            # Heuristic fallback
            if any(x in user_in for x in ["*.", "?*", "*?"]):
                return ("file", user_in)
            if user_in.strip().isupper() and 1 <= len(user_in.strip()) <= 5:
                return ("finance", user_in.strip())
            return ("web", user_in)
    route = decision.get("route", "").strip().lower()
    query = decision.get("query", "").strip() or user_in
    route = decision.get("route", "").strip().lower()
    query = decision.get("query", "").strip() or user_in
    
    # Accept weather as a valid route
    valid_routes = {"web", "finance", "file", "weather"}
    if route not in valid_routes:
        # Heuristic fallback
        low = user_in.lower()
        if any(x in user_in for x in ["*.", "?*", "*?"]):
            route = "file"
        elif low.startswith(("price ", "ticker ", "quote ")) or (
            user_in.strip().isupper() and 1 <= len(user_in.strip()) <= 5
        ):
            route = "finance"
        elif any(k in low for k in ["weather", "temperature", "forecast", "humidity", "wind"]):
            route = "weather"
        else:
            route = "web"
    
    return (route, query)

    #if route not in {"web", "finance", "file"}:
    #    if any(x in user_in for x in ["*.", "?*", "*?"]):
    #        route = "file"
    #    elif user_in.strip().isupper() and 1 <= len(user_in.strip()) <= 5:
    #        route = "finance"
    #    else:
    #        route = "web"
    #return (route, query)


def dispatch(user_in: str):
    # 1) Manual override if provided
    choice = manual_override(user_in)
    if choice:
        route, query = choice
    else:
        # 2) Let the LLM router decide
        route, query = llm_route(user_in)

    # >>> LOG the router's decision <<<
    print(f"\n[Router] route={route} | query={query}")

    # Dispatch to the chosen agent
    if route == "web":
        run_web_search(query)
    elif route == "finance":
        run_finance_lookup(query)
    elif route == "weather":
        run_weather_lookup(query)
    else:
        run_file_search(query)

# ===== CLI =====
if __name__ == "__main__":
    print(
        "\nType your request and the LLM will choose the right agent automatically.\n"
        "Manual overrides (optional):\n"
        "  web: <query>        -> Force Web Agent\n"
        "  fin: <ticker/query> -> Force Finance Agent\n"
        "Examples:\n"
        "  latest news on quantum dots\n"
        "  AAPL\n"
        "  *.csv\n"
        "  web: compare M2 vs Snapdragon X Elite\n"
        "  fin: Show analyst recommendations for MSFT\n"
        "  weather: What's the current weather in Tokyo?\n"
        "  exit\n"
    )
    while True:
        user_in = input("> ").strip()
        if not user_in:
            continue
        if user_in.lower() == "exit":
            print("Exiting.")
            break
        dispatch(user_in)

