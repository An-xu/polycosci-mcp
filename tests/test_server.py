"""Check how the server chooses its mode and waits for the library: python tests/test_server.py"""
import sys
import tempfile
from concurrent.futures import Future
from pathlib import Path
from threading import Event
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server  # noqa: E402
from polycosci.governance import mcp_stdio_main  # noqa: E402
from polycosci.governance.adapters_local import build_candidate  # noqa: E402
from polycosci.governance.mcp_server import (  # noqa: E402
    ServerNotReady,
    _mcp_refusal,
    _wait_until_ready,
    mcp_tool_result,
)
from polycosci.governance.mcp_stdio_main import build_demo_server, main  # noqa: E402


def variables(library: str) -> dict[str, str]:
    env = {"POLYCOSCI_LIBRARY": library, "POLYCOSCI_LOOP_GRANT": "of another run", "HOME": "/home"}
    server.choose_mode(env)
    return env


def test_choose_mode() -> None:
    demo, next_demo = variables(""), variables("")
    assert demo["POLYCOSCI_MCP_MODE"] == "demo" and "POLYCOSCI_LOOP_GRANT" not in demo
    assert demo["POLYCOSCI_MCP_EVENT_LOG"] != next_demo["POLYCOSCI_MCP_EVENT_LOG"]
    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder) / "own.csv"
        library.write_text("smiles\n*CC*\n")
        own = variables(f" {library} ")
        assert own["POLYCOSCI_MCP_MODE"] == "search" and own["POLYCOSCI_ELIGIBLE_UNIVERSE"] == str(library)
        assert "POLYCOSCI_LOOP_GRANT" not in own

        library.write_text("SMILES\n" + "*CC*\n" * server.LARGE_LIBRARY)
        large = variables(str(library))
        assert large["POLYCOSCI_UNIVERSE_SOURCE"] == "pi1m" and large["POLYCOSCI_PI1M_CSV"] == str(library)
    try:
        variables(str(library))
    except SystemExit as stop:
        assert "is not a file" in str(stop)
    else:
        raise AssertionError("a missing library must stop the server")


def test_start_before_install() -> None:
    may_install = Event()

    def serve(tool_list, loading: Future) -> None:
        assert not loading.done()  # the client gets the tools before the packages are there
        may_install.set()
        demo = loading.result(60)
        assert demo.dispatch("server_info", {}).output.mode == "demo"
        assert [tool.spec for tool in tool_list.tools] == [tool.spec for tool in demo.tools]

    with tempfile.TemporaryDirectory() as folder:
        env = {"POLYCOSCI_MCP_MODE": "demo", "POLYCOSCI_MCP_EVENT_LOG": f"{folder}/log.jsonl"}
        assert main(env=env, serve=serve, install=may_install.wait) == 0


def test_wait_until_ready() -> None:
    def refusal(loading: Future) -> dict:
        try:
            _wait_until_ready(loading, timeout_sec=0.01)
        except ServerNotReady as exc:
            return _mcp_refusal("resolve", exc)
        raise AssertionError("must refuse")

    loading: Future = Future()
    assert "still getting ready" in refusal(loading)["guidance"]
    for error in (ValueError("row 3 is wrong"), TimeoutError("the network drive does not answer")):
        failed: Future = Future()
        failed.set_exception(error)
        assert refusal(failed)["error_type"] == "not_ready"
        assert str(error) in refusal(failed)["guidance"]

    ready: Future = Future()
    ready.set_result("the loaded server")
    assert _wait_until_ready(ready) == "the loaded server"


def test_failed_count_is_not_zero() -> None:
    demo = build_demo_server()

    def count(smarts: str) -> dict:
        card = {
            "selection_criterion": {"substructure_smarts": [smarts]},
            "provenance": {"llm_model": "test", "prompt_hash": "", "output_hash": ""},
        }
        return mcp_tool_result("resolve_count", demo.dispatch("resolve_count", {"card": card}))

    assert count("[#8]")["n_matched"] == 1 and count("[Fe]")["n_matched"] == 0
    failed = count("[")
    assert failed["status"] == "failed" and "n_matched" not in failed


def test_changed_library_does_not_match_its_cache() -> None:
    def read(pi1m_cap: int | None) -> tuple[list, str]:
        library.write_text("SMILES\n*OO*\n")  # the file changes while the server reads it
        return [build_candidate("*CC*", source="PI1M")], "PI1M"

    with tempfile.TemporaryDirectory() as folder:
        library = Path(folder) / "PI1M.csv"
        library.write_text("SMILES\n*CC*\n")
        with (
            patch.dict("os.environ", {"POLYCOSCI_PI1M_CSV": str(library)}),
            patch.object(mcp_stdio_main, "_PI1M_ELIGIBLE_FLOOR", 1),
            patch("polycosci.governance.universe_sources.load_real_universe", read),
        ):
            assert len(mcp_stdio_main.derive_pi1m_eligible({}, training_set=None)) == 1
            assert Path(f"{library}.eligible_cache.json").exists()
            assert mcp_stdio_main._read_pi1m_eligible_cache({}) is None


if __name__ == "__main__":
    test_choose_mode()
    test_start_before_install()
    test_wait_until_ready()
    test_failed_count_is_not_zero()
    test_changed_library_does_not_match_its_cache()
    print("ok")
