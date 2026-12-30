"""Get a model: fitting, the catalog, Hugging Face lookups and the downloader,
against a local stand-in for the Hub (tests/hf_stub.py)."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch

from flyweight import models
from tests.hf_stub import HubStub, StubFile

GB = 2**30


def wait_for(predicate, timeout: float = 20.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.05)
    raise AssertionError("timed out")


class FitTests(unittest.TestCase):
    def test_levels_follow_the_hardware(self) -> None:
        gpu = models.Machine(ram=32 * GB, vram=12 * GB, gpu="RTX", disk_free=500 * GB)
        cpu = models.Machine(ram=16 * GB, vram=0, gpu="", disk_free=500 * GB)
        self.assertEqual(models.fit(5 * GB, False, gpu)["level"], "great")
        self.assertEqual(models.fit(9 * GB, False, gpu)["level"], "good")     # mostly on the GPU
        self.assertEqual(models.fit(18.6 * GB, True, gpu)["level"], "good")   # MoE: experts in RAM
        self.assertEqual(models.fit(20 * GB, False, gpu)["level"], "slow")
        self.assertEqual(models.fit(40 * GB, True, gpu)["level"], "no")
        self.assertEqual(models.fit(2.5 * GB, False, cpu)["level"], "good")
        self.assertEqual(models.fit(5 * GB, False, cpu)["level"], "slow")
        self.assertEqual(models.fit(30 * GB, False, cpu)["level"], "no")
        full = models.Machine(ram=64 * GB, vram=24 * GB, gpu="RTX", disk_free=3 * GB)
        self.assertEqual(models.fit(5 * GB, False, full)["label"], "Not enough disk space")


class EstimateTests(unittest.TestCase):
    """The numbers the first page shows, against speeds recorded on real hardware."""

    laptop = models.Machine(ram=62 * GB, vram=12227 * 2**20, gpu="RTX 5070 Ti Laptop",
                            disk_free=500 * GB, gpu_bandwidth=672e9, ram_bandwidth=60e9)

    def test_it_lands_near_recorded_speeds(self) -> None:
        for loaded, active, low, high in (
                (int(6.9e9), 1.0, 36, 48),       # 27B dense, all on the GPU: 41.7
                (int(21.2e9), 3 / 35, 70, 105),  # Qwen4 35B-A3B without drafting: 80
                (int(37e9), 7 / 95, 36, 54)):    # NemoChonk 95B-A7B: 42-50
            speed = models.estimate(loaded, self.laptop, active)["tokens"]
            self.assertTrue(low <= speed <= high, f"{loaded}: {speed}")

    def test_a_dense_model_that_spills_is_slow_and_a_mixture_is_not(self) -> None:
        dense = models.estimate(20 * GB, self.laptop)
        mixture = models.estimate(20 * GB, self.laptop, active=0.1)
        self.assertLess(dense["tokens"], 6)
        self.assertGreater(mixture["tokens"], 60)
        self.assertAlmostEqual(dense["gpu"], self.laptop.vram * 0.92)
        self.assertGreater(dense["ram"], 8 * GB)

    def test_a_processor_only_model_leaves_the_gpu_alone(self) -> None:
        result = models.estimate(4 * GB, self.laptop, cpu=True)
        self.assertEqual(result["gpu"], 0)
        self.assertLess(result["tokens"], models.estimate(4 * GB, self.laptop)["tokens"])

    def test_unknown_bandwidth_still_gives_a_number(self) -> None:
        for vram in (0, 8 * GB, 24 * GB):
            machine = models.Machine(ram=32 * GB, vram=vram, gpu="", disk_free=0)
            self.assertGreater(models.estimate(3 * GB, machine)["tokens"], 0)

    def test_names_say_how_much_of_a_mixture_is_active(self) -> None:
        self.assertAlmostEqual(models.active_share("unsloth/Qwen3-30B-A3B-GGUF"), 0.1)
        self.assertEqual(models.active_share("Qwen3-8B-Q4_K_M.gguf"), 1.0)


class LocalModelTests(unittest.TestCase):
    catalog: list[dict[str, object]] = [
        {"id": "q4", "name": "Qwen4 35B-A3B", "repo": "unsloth/Qwen4-35B-A3B-GGUF", "table_shards": 1}]
    machine = models.Machine(ram=62 * GB, vram=12 * GB, gpu="RTX", disk_free=0)

    def test_a_file_is_matched_to_the_catalog_whatever_its_quantization(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = root / "Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
            first.write_bytes(b"GGUF" + b"\0" * 996)
            (root / "Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf").write_bytes(b"\0" * 500)
            found = models.describe_local(first, self.catalog, self.machine, 97.5)
            assert found is not None
            self.assertEqual((found["id"], found["name"], found["quant"], found["size"], found["measured"]),
                             ("q4", "Qwen4 35B-A3B", "UD-Q4_K_M", 1500, 97.5))
            finetune = root / "Swift-Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf"
            finetune.write_bytes(b"GGUF")
            other = models.describe_local(finetune, self.catalog, self.machine)
            assert other is not None
            self.assertEqual((other["id"], other["name"]), ("", "Swift Qwen4 35B A3B Uncensored"))
            self.assertIsNone(models.describe_local(root / "gone.gguf", self.catalog, self.machine))

    def test_the_table_kept_on_disk_is_not_counted_as_memory(self) -> None:
        self.assertEqual(models._loaded_bytes([10, 5], self.catalog[0]), 10)
        self.assertEqual(models._loaded_bytes([10], self.catalog[0]), 10)
        self.assertEqual(models._loaded_bytes([10, 5], None), 15)


class NamingTests(unittest.TestCase):
    def test_quantization_and_architecture(self) -> None:
        self.assertEqual(models.quant_of("Qwen3-8B-Q4_K_M.gguf"), "Q4_K_M")
        self.assertEqual(models.quant_of("Qwen3-30B-A3B-UD-Q4_K_XL.gguf"), "UD-Q4_K_XL")
        self.assertEqual(models.quant_of("m-IQ4_XS-00001-of-00002.gguf"), "IQ4_XS")
        for name, verdict in [("qwen3", "yes"), ("qwen3moe", "yes"), ("gemma4", "yes"),
                              ("lfm2", "yes"), ("qwen2", "no"), ("qwenimage21-dit", "no"),
                              ("llama", "no"), ("", "unknown")]:
            self.assertEqual(models.architecture_support(name), verdict, name)

    def test_variants_group_shards_and_drop_incomplete_sets(self) -> None:
        files = [models.HubFile(p, 10, "", models.quant_of(p)) for p in (
            "M-Q4_K_M-00001-of-00002.gguf", "M-Q4_K_M-00002-of-00002.gguf",
            "M-Q8_0-00001-of-00002.gguf",                     # its part 2 is missing
            "M-Q6_K.gguf", "mmproj-F16.gguf", "mmproj-Q8_0.gguf",
            "MTP/mtp-M-Q8_0.gguf")]                          # a draft block, not a model
        found, projectors = models.variants(files)
        self.assertEqual([(v.quant, len(v.files), v.size) for v in found],
                         [("Q6_K", 1, 10), ("Q4_K_M", 2, 20)])
        self.assertEqual(models.pick_projector(projectors).path, "mmproj-F16.gguf")
        self.assertEqual(models.pick_variant(found, ["Q5_K_M", "Q4_K_M"]).quant, "Q4_K_M")
        self.assertEqual(models.pick_variant(found, ["Q2_K"]).quant, "Q4_K_M")  # the Q4 fallback


class CatalogTests(unittest.TestCase):
    def test_the_bundled_catalog_is_complete(self) -> None:
        entries = models.load_catalog(fetch=False)
        self.assertGreater(len(entries), 3)
        for entry in entries:
            for key in ("id", "name", "repo", "quants", "description", "good", "weak", "rank"):
                self.assertIn(key, entry, entry.get("id"))
            self.assertRegex(entry["repo"], r"^[\w.-]+/[\w.-]+$")
        self.assertEqual(len({e["id"] for e in entries}), len(entries))

    def test_a_cached_copy_wins_over_the_bundled_one_and_bad_files_are_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            cache = Path(directory) / "catalog.json"
            cache.write_text(json.dumps({"models": [{"repo": "a/b", "name": "Cached"}]}))
            self.assertEqual(models.load_catalog(cache, fetch=False)[0]["name"], "Cached")
            # A list older than the app: what it lacks comes from the app's own.
            cache.write_text(json.dumps({"models": [{
                "id": "qwen4-35b-a3b", "repo": "unsloth/Qwen4-35B-A3B-GGUF", "name": "Older"}]}))
            entry = models.load_catalog(cache, fetch=False)[0]
            self.assertEqual((entry["name"], entry["table_shards"]), ("Older", 1))
            self.assertTrue(entry["good"])
            cache.write_text('{"models": "nope"}')
            self.assertNotEqual(models.load_catalog(cache, fetch=False)[0]["name"], "Cached")


class HubTests(unittest.TestCase):
    def setUp(self) -> None:
        self._dir = tempfile.TemporaryDirectory()
        self.root = Path(self._dir.name)
        self.hub = HubStub()
        self.data = b"GGUF" + os.urandom(3 * (1 << 20) + 123)
        self.hub.add("org/Small-GGUF", [StubFile("Small-Q8_0.gguf", self.data),
                                         StubFile("Small-Q4_K_M.gguf", b"GGUF" + b"q" * 100),
                                         StubFile("mmproj-Small-F16.gguf", b"GGUF" + b"v" * 50)])
        self.hub.add("org/Gated-GGUF", [StubFile("G-Q4_K_M.gguf", b"GGUF")], gated=True)
        self.hub.add("org/Old-GGUF", [StubFile("O-Q4_K_M.gguf", b"GGUF")], architecture="qwen2")
        self.hub.start()
        self.env = patch.dict(os.environ, {"HF_ENDPOINT": self.hub.url})
        self.env.start()
        self.machine = models.Machine(ram=32 * GB, vram=12 * GB, gpu="RTX", disk_free=500 * GB)

    def tearDown(self) -> None:
        self.env.stop()
        self.hub.stop()
        self._dir.cleanup()

    def test_search_and_repository_details(self) -> None:
        results = {r["repo"]: r for r in models.search("gguf")}
        self.assertEqual(results["org/Small-GGUF"]["supported"], "yes")
        self.assertEqual(results["org/Old-GGUF"]["supported"], "no")
        self.assertTrue(results["org/Gated-GGUF"]["gated"])
        details = models.repo_details("org/Small-GGUF", self.machine)
        self.assertEqual([v["quant"] for v in details["variants"]], ["Q4_K_M", "Q8_0"])
        self.assertEqual(details["projector"]["path"], "mmproj-Small-F16.gguf")
        with self.assertRaises(models.HubError):
            models.repo_details("org/Missing", self.machine)

    def test_a_catalog_entry_resolves_its_real_file(self) -> None:
        entry = {"id": "s", "name": "Small", "repo": "org/Small-GGUF", "quants": ["Q8_0"],
                 "vision": True}
        resolved = models.resolve_entry(entry, self.machine)
        self.assertTrue(resolved["available"])
        self.assertEqual([f["path"] for f in resolved["files"]],
                         ["Small-Q8_0.gguf", "mmproj-Small-F16.gguf"])
        self.assertEqual(resolved["fit"]["level"], "great")
        missing = models.resolve_entry({"id": "m", "name": "M", "repo": "org/Missing"}, self.machine)
        self.assertFalse(missing["available"])
        self.assertIn("not found", missing["error"])

    def downloads(self) -> tuple[models.Downloads, list]:
        finished: list = []
        return models.Downloads(lambda: self.root, finished.append), finished

    def files(self, repo: str = "org/Small-GGUF") -> list[dict]:
        return models.resolve_entry({"id": "x", "name": "x", "repo": repo, "quants": ["Q8_0"]},
                                    self.machine)["files"]

    def test_projects_beside_the_models_are_not_read_to_the_bottom(self) -> None:
        for name in ("lab/model/Q4/found.gguf", "repo/found-too.GGUF", "app/node_modules/x/no.gguf",
                     "app/.git/no.gguf", "app/a/b/c/d/no.gguf"):
            path = self.root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"GGUF")
        self.assertEqual({m["file"] for m in models.library(self.root)}, {"found.gguf", "found-too.GGUF"})

    def test_download_verifies_and_lands_in_the_library(self) -> None:
        queue, finished = self.downloads()
        job = queue.add("org/Small-GGUF", "Small", self.files())
        wait_for(lambda: finished)
        target = self.root / "org__Small-GGUF" / "Small-Q8_0.gguf"
        self.assertEqual(target.read_bytes(), self.data)
        self.assertEqual(finished[0].result, str(target))
        self.assertEqual(job.done, job.total)
        library = models.library(self.root)
        self.assertEqual([(m["name"], m["repo"]) for m in library], [("Small", "org/Small-GGUF")])
        for elsewhere in (str(self.root.parent), str(library[0]["folder"])):
            with self.assertRaises(ValueError):
                models.delete_model(self.root, elsewhere)
        models.delete_model(self.root, library[0]["path"])
        self.assertEqual(models.library(self.root), [])
        self.assertEqual(list(self.root.iterdir()), [])

    def test_deleting_a_model_leaves_everything_else(self) -> None:
        folder = self.root / "org__Small-GGUF"
        (folder / "split").mkdir(parents=True)
        for name in ("M-Q4_K_M.gguf", "M-Q8_0.gguf", "mmproj-M-F16.gguf", "mine-mmproj.gguf",
                     "notes.txt", "split/M-Q6_K-00001-of-00002.gguf",
                     "split/M-Q6_K-00002-of-00002.gguf", "split/M-Q6_K-00001-of-00003.gguf"):
            (folder / name).write_bytes(b"GGUF")
        (folder / models.SIDECAR).write_text(json.dumps({
            "repo": "org/Small-GGUF", "name": "M",
            "files": [{"path": "M-Q8_0.gguf"}, {"path": "mmproj-M-F16.gguf"}]}))

        def left() -> list[str]:
            return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                          if p.is_file() and p.name != models.SIDECAR)

        models.delete_model(self.root, str(folder / "M-Q4_K_M.gguf"))
        self.assertNotIn("M-Q4_K_M.gguf", left())
        self.assertEqual(len(left()), 7)
        models.delete_model(self.root, str(folder / "split" / "M-Q6_K-00001-of-00002.gguf"))
        self.assertEqual(left(), ["M-Q8_0.gguf", "mine-mmproj.gguf", "mmproj-M-F16.gguf",
                                  "notes.txt", "split/M-Q6_K-00001-of-00003.gguf"])
        models.delete_model(self.root, str(folder / "split" / "M-Q6_K-00001-of-00003.gguf"))
        self.assertFalse((folder / "split").exists())
        # The projector it was downloaded with goes with the last model.
        models.delete_model(self.root, str(folder / "M-Q8_0.gguf"))
        self.assertEqual(left(), ["mine-mmproj.gguf", "notes.txt"])
        self.assertFalse((folder / models.SIDECAR).exists())

    def test_the_login_token_stays_with_the_first_host(self) -> None:
        seen: list[tuple[str, str | None]] = []

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_: object) -> None:
                pass

            def do_GET(self) -> None:
                seen.append((self.path, self.headers.get("Authorization")))
                target = {"/elsewhere": other, "/here": "/end"}.get(self.path)
                self.send_response(302 if target else 200)
                if target:
                    self.send_header("Location", target)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        servers = [ThreadingHTTPServer(("127.0.0.1", 0), Handler) for _ in range(2)]
        for server in servers:
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)
        home, away = (f"http://127.0.0.1:{s.server_address[1]}" for s in servers)
        other = away + "/end"
        with patch.dict(os.environ, {"HF_ENDPOINT": home, "HF_TOKEN": "t"}):
            models._get_json("/here")
            models._get_json("/elsewhere")
        self.assertEqual(seen, [("/here", "Bearer t"), ("/end", "Bearer t"),
                                ("/elsewhere", "Bearer t"), ("/end", None)])

    def test_pause_then_resume_continues_where_it_stopped(self) -> None:
        self.hub.delay = 0.3
        queue, finished = self.downloads()
        job = queue.add("org/Small-GGUF", "Small", self.files())
        wait_for(lambda: job.done > 0)
        queue.pause(job.id)
        wait_for(lambda: job.state == "paused")
        part = self.root / "org__Small-GGUF" / "Small-Q8_0.gguf.part"
        partial = part.stat().st_size
        self.assertGreater(partial, 0)
        self.hub.delay = 0
        self.hub.requests.clear()
        queue.resume(job.id)
        wait_for(lambda: finished)
        self.assertEqual((self.root / "org__Small-GGUF" / "Small-Q8_0.gguf").read_bytes(), self.data)
        self.assertTrue(any("resolve" in r for r in self.hub.requests))

    def test_a_corrupt_file_is_deleted_and_reported(self) -> None:
        queue, _ = self.downloads()
        files = self.files()
        files[0]["sha256"] = "0" * 64
        job = queue.add("org/Small-GGUF", "Small", files)
        wait_for(lambda: job.state == "failed")
        self.assertIn("checksum", job.error)
        self.assertFalse((self.root / "org__Small-GGUF" / "Small-Q8_0.gguf").exists())
        self.assertFalse((self.root / "org__Small-GGUF" / "Small-Q8_0.gguf.part").exists())

    def test_gated_models_and_unsafe_names_are_refused(self) -> None:
        queue, _ = self.downloads()
        job = queue.add("org/Gated-GGUF", "Gated", [{"path": "G-Q4_K_M.gguf", "size": 4}])
        wait_for(lambda: job.state == "failed")
        self.assertIn("login", job.error)
        for bad in ("../escape.gguf", "/etc/passwd", "C:/x.gguf", "C:x.gguf", "a\\..\\..\\x.gguf",
                    "\\\\host\\share\\x.gguf", "x.gguf:stream", "a//x.gguf", ""):
            with self.assertRaises(ValueError, msg=bad):
                queue.add("org/Small-GGUF", "x", [{"path": bad, "size": 1}])
        for bad in ("..", "../x", "org/..", "a/b/c", "C:/x", "", "."):
            with self.assertRaises(ValueError, msg=bad):
                queue.add(bad, "x", [{"path": "x.gguf", "size": 1}])

    def test_cancel_removes_the_partial_file(self) -> None:
        self.hub.delay = 0.3
        queue, _ = self.downloads()
        job = queue.add("org/Small-GGUF", "Small", self.files())
        wait_for(lambda: job.done > 0)
        queue.remove(job.id)
        self.assertEqual(queue.snapshot(), [])
        self.assertFalse((self.root / "org__Small-GGUF" / "Small-Q8_0.gguf.part").exists())


if __name__ == "__main__":
    unittest.main()
