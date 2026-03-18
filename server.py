from datetime import datetime
from mcp.server.fastmcp import FastMCP

# Initialize FastMCP server
mcp = FastMCP("test-server")


@mcp.tool()
def echo(message: str) -> str:
    return message


@mcp.tool()
def add(a: float, b: float) -> float:
    return a + b


@mcp.tool()
def get_time() -> str:
    return datetime.now().isoformat()


@mcp.tool()
def reverse_string(text: str) -> str:
    return text[::-1]


def main():
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
