"""Exercise real SDK stdio and mocked GPU dispatch without model downloads."""
import asyncio
import sys
from pathlib import Path
import tempfile
from unittest.mock import patch
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
import agent


async def check():
    params = StdioServerParameters(command=sys.executable, args=[str(agent.ROOT/"agent.py")])
    async with stdio_client(params) as streams, ClientSession(*streams) as client:
        await client.initialize()
        tools = (await client.list_tools()).tools
        assert {t.name for t in tools} == {"generate_mesh","mesh_status","resume_mesh"}
        for name, args in [("generate_mesh",{"image":"../bad.png"}),("generate_mesh",{"image":"bad.png","precision":"fp8"}),("mesh_status",{"job_id":"../bad"})]:
            assert (await client.call_tool(name,args)).isError
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"test.png").touch()
        with patch.object(agent,"INBOX",root), patch.object(agent,"RUNS",root/"runs"), patch.object(agent,"ENGINE",Path(sys.executable)), patch.object(agent.subprocess,"Popen") as popen:
            for mode in ("int8","bf16"):
                job = agent.generate_mesh("test.png",mode)
                cmd = popen.call_args.args[0]
                assert cmd[cmd.index("--precision")+1] == mode
                popen.return_value.poll.return_value = None
                assert agent.mesh_status(job["job_id"])["state"]=="running"
                popen.return_value.poll.return_value = 1
                assert agent.mesh_status(job["job_id"])["state"]=="failed"
                agent.resume_mesh(job["job_id"])
                assert popen.call_args.args[0] == cmd
    print("MCP stdio, input rejection, dispatch and resume passed")


if __name__=="__main__":
    asyncio.run(check())
