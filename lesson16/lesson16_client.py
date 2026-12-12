import asyncio
from pathlib import Path
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

params = StdioServerParameters(command="python", args=[str(Path(__file__).with_name("lesson16_server.py"))])

async def main():
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            # TODO: print each tool's name, description and inputSchema
            for tool in tools.tools:
                print(f"Tool name: {tool.name}")
                print(f"Description: {tool.description}")
                print(f"Input Schema: {tool.input_schema}\n")

            result = await session.call_tool("search_docs", {"query": "return policy electronics"})
            # TODO: print result.content (it is a list of content blocks; find the text)
            for block in result.content:
                if hasattr(block, 'text'):
                    print(f"Text: {block.text}")

asyncio.run(main())