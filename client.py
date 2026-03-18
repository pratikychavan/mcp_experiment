import asyncio
import json
import os
import sys

from dotenv import load_dotenv
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from openai import AsyncOpenAI

load_dotenv()

# ── Config ────────────────────────────────────────────────────────────────────
# Defaults work with OpenAI. Override via .env for other providers, e.g.:
#   OPENAI_BASE_URL=http://localhost:11434/v1   # Ollama
#   OPENAI_API_KEY=ollama
#   OPENAI_MODEL=llama3.2
API_KEY = os.getenv("OPENAI_API_KEY", "")
BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
SERVER_SCRIPT = os.getenv("MCP_SERVER", "server.py")
# ──────────────────────────────────────────────────────────────────────────────


def mcp_tools_to_openai(tools) -> list[dict]:
    """Convert MCP tool definitions to the OpenAI function-calling format."""
    return [
        {
            "type": "function",
            "function": {
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.inputSchema,
            },
        }
        for tool in tools
    ]


async def run():
    if not API_KEY:
        print("Error: OPENAI_API_KEY is not set. Add it to a .env file or export it.")
        sys.exit(1)

    client = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)

    server_params = StdioServerParameters(
        command=sys.executable,
        args=[SERVER_SCRIPT],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            result = await session.list_tools()
            tools = result.tools
            openai_tools = mcp_tools_to_openai(tools)

            print(f"Connected to MCP server — {len(tools)} tool(s) available:")
            for t in tools:
                print(f"  • {t.name}: {t.description}")
            print(f"\nModel : {MODEL}")
            print(f"Type 'quit' or 'exit' to stop.\n")

            messages: list[dict] = []

            while True:
                try:
                    user_input = input("You: ").strip()
                except (EOFError, KeyboardInterrupt):
                    print("\nGoodbye!")
                    break

                if user_input.lower() in ("quit", "exit", ""):
                    print("Goodbye!")
                    break

                messages.append({"role": "user", "content": user_input})

                while True:
                    response = await client.chat.completions.create(
                        model=MODEL,
                        messages=messages,
                        tools=openai_tools,
                        tool_choice="auto",
                    )
                    msg = response.choices[0].message
                    messages.append(msg.model_dump(exclude_unset=True))

                    if not msg.tool_calls:
                        print(f"Assistant: {msg.content}\n")
                        break

                    for tc in msg.tool_calls:
                        fn = tc.function.name
                        args = json.loads(tc.function.arguments)
                        print(f"  [calling tool: {fn}({args})]")

                        tool_result = await session.call_tool(fn, args)
                        content = (
                            tool_result.content[0].text
                            if tool_result.content
                            else ""
                        )

                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": content,
                            }
                        )


def main():
    asyncio.run(run())


if __name__ == "__main__":
    main()
