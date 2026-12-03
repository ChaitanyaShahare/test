"""
Offline teaching demo: Multi-Agent Coordination and Human-in-the-Loop (HITL).

NOTE: Neither multi-agent coordination nor human-in-the-loop approval is
implemented in the main Meridian Wealth app (which is a single-agent,
read-only system). This standalone script demonstrates both concepts offline
using the real database tools from Src/agent.py and a scripted fake LLM.

Run from the project root (no API keys needed):
    python examples/multi_agent_and_hitl_demo.py
    python examples/multi_agent_and_hitl_demo.py --interactive   # type y/n yourself
"""

import sys
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from Src.agent import portfolio_lookup, market_data_search, calculate_metrics


class ScriptedLLM(GenericFakeChatModel):
    """Fake LLM that plays back pre-written AIMessages in order."""

    def bind_tools(self, tools, **kwargs):
        return self


def call(tool_name: str, args: dict, call_id: str) -> AIMessage:
    """Helper to build a scripted tool-call message."""
    return AIMessage(content="", tool_calls=[{"name": tool_name, "args": args, "id": call_id}])


# =============================================================================
# DEMO 1: Multi-Agent Architecture (Supervisor -> Specialists)
# =============================================================================
# CONCEPT: Multi-agent architecture (roles, coordination, communication)
# Instead of one agent holding every tool and instruction, work is split across
# focused specialists. A supervisor delegates sub-tasks, gathers each
# specialist's message, and combines them into the final briefing.

def run_portfolio_specialist(client_id: str) -> str:
    """Specialist 1: owns client holdings and return math."""
    script = iter([
        call("portfolio_lookup", {"client_id": client_id}, "p1"),
        call("calculate_metrics", {"expression": "percentage of 596000 out of 2532500"}, "p2"),
        AIMessage(content=(
            f"[Portfolio Specialist] Checked {client_id} via portfolio_lookup and "
            "calculate_metrics. Prepared holdings summary."
        )),
    ])
    specialist = create_agent(
        model=ScriptedLLM(messages=script),
        tools=[portfolio_lookup, calculate_metrics],
        system_prompt="You are a Portfolio Specialist. Only inspect client holdings and math.",
    )
    result = specialist.invoke({"messages": [{"role": "user", "content": f"Summarize {client_id}."}]})
    return str(result["messages"][-1].content)


def run_market_specialist(ticker: str) -> str:
    """Specialist 2: owns market prices, valuation, and analyst ratings."""
    script = iter([
        call("market_data_search", {"query": ticker}, "m1"),
        AIMessage(content=f"[Market Specialist] Checked {ticker} in market_data."),
    ])
    specialist = create_agent(
        model=ScriptedLLM(messages=script),
        tools=[market_data_search],
        system_prompt="You are a Market Specialist. Only inspect market data.",
    )
    result = specialist.invoke({"messages": [{"role": "user", "content": f"Check market data for {ticker}."}]})
    return str(result["messages"][-1].content)


def demo_multi_agent_supervisor():
    print("\n### DEMO 1: Multi-Agent Supervisor -> Specialists (NOT in main app) ###\n")
    client_id = "CLT-003"
    ticker = "ADANIENT"

    print(f"Supervisor: delegating portfolio check for {client_id} and market check for {ticker}...")
    portfolio_report = run_portfolio_specialist(client_id)
    market_report = run_market_specialist(ticker)

    print("  1.", portfolio_report)
    print("  2.", market_report)
    print("Supervisor final synthesis:")
    print(f"  Combined {client_id} portfolio report + {ticker} market snapshot into one briefing.")


# =============================================================================
# DEMO 2: Safety — Human-in-the-Loop (HITL) Approval Gate
# =============================================================================
# CONCEPT: Safety - human-in-the-loop (HITL)
# Read-only tools (like portfolio_lookup) are safe to run automatically. If an
# agent ever gained a tool that changes real data or places a trade, code should
# pause BEFORE execution and require an explicit human approval decision.

def execute_rebalance_order(
    client_id: str,
    ticker: str,
    shares: int,
    approve_fn: Callable[[str], bool],
) -> str:
    """Simulate a state-changing trade gated by a human approval callback."""
    proposal = f"PROPOSED ACTION: Buy {shares} shares of {ticker} for {client_id}"
    print(f"  Agent proposes -> {proposal}")

    if not approve_fn(proposal):
        return "BLOCKED: Human reviewer rejected the trade. No changes were made."

    return f"EXECUTED: Recorded buy order for {shares} shares of {ticker} ({client_id})."


def demo_human_in_the_loop(interactive: bool = False):
    print("\n### DEMO 2: Human-in-the-Loop safety gate (NOT in main app) ###\n")

    if interactive:
        def ask_human(proposal: str) -> bool:
            answer = input(f"  Approve '{proposal}'? [y/N]: ").strip().lower()
            return answer in ("y", "yes")

        print("Outcome:", execute_rebalance_order("CLT-003", "ADANIENT", 50, ask_human))
        return

    print("Case A (human rejects):")
    print("  Result ->", execute_rebalance_order("CLT-003", "ADANIENT", 50, lambda _: False))

    print("Case B (human approves):")
    print("  Result ->", execute_rebalance_order("CLT-003", "ADANIENT", 50, lambda _: True))


if __name__ == "__main__":
    interactive_flag = "--interactive" in sys.argv
    demo_multi_agent_supervisor()
    demo_human_in_the_loop(interactive=interactive_flag)
