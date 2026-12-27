import os
from pathlib import Path
import subprocess
import unittest


def records(mode, active, oracle, host="1"):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="-1", LLAMA_DFLASH_DEV=host)
    for name in ("CHONK_HOPT_K_VERIFY_COLD", "CHONK_HOPT_K_DRAFT", "CHONK_HOPT_K_VERIFY_MIN"):
        env.pop(name, None)
    for key, value in (("CHONK_SPEC_UNION", active), ("CHONK_SPEC_UNION_ORACLE", oracle)):
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    result = subprocess.run([os.environ["CHONK_UNION_EXE"], mode], env=env, capture_output=True, timeout=120)
    if result.returncode:
        raise AssertionError(result.stderr[-3000:].decode(errors="replace"))
    data = {"case": {}, "layer": []}
    for line in result.stdout.decode().splitlines():
        fields = line.split()
        if not fields:
            continue
        key = fields[0]
        if key == "logits":
            data[key] = bytes.fromhex(fields[1])
        elif key in {"case", "layer", "policy", "dspark", "gold"}:
            values = tuple(map(int, fields[1:]))
            if key == "case":
                if values[:2] in data[key]:
                    raise AssertionError("duplicate case")
                data[key][values[:2]] = values[2:]
            elif key == "layer":
                data[key].append(values)
            else:
                data[key] = values
    return data


@unittest.skipUnless(os.environ.get("CHONK_UNION_EXE"), "set CHONK_UNION_EXE to the CPU test binary")
class UnionTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.direct = records("direct", "1", None)
        cls.serial = records("oracle", "1", "1")
        cls.off = records("off", "0", "1")
        cls.default = records("off", None, None)

    def test_default_and_off(self):
        self.assertEqual(self.off, self.default)
        self.assertEqual(len(self.off["logits"]), 4096)
        self.assertFalse(self.off["case"])
        self.assertEqual(self.off["gold"], self.direct["gold"])
        self.assertEqual(self.off["gold"], self.serial["gold"])
        if os.environ.get("CHONK_UNION_BASELINE"):
            baseline = Path(os.environ["CHONK_UNION_BASELINE"]).read_text().splitlines()
            self.assertEqual(self.off["logits"], bytes.fromhex(next(x[7:] for x in baseline if x.startswith("logits "))))

    def compare(self, width, accepted):
        key = width, accepted
        actual = self.direct["case"][key][2:]
        expected = self.serial["case"][key][2:]
        self.assertEqual(len(actual), 16)
        self.assertEqual(actual, expected)
        self.assertEqual(actual, self.off["gold"][1:])

    def test_accept_all(self):
        for width in range(1, 5):
            self.compare(width, width)

    def test_reject_first(self):
        for width in range(1, 5):
            self.compare(width, 0)

    def test_partial_and_hybrid_continuation(self):
        for width in range(2, 5):
            for accepted in range(1, width):
                self.compare(width, accepted)

    def test_decode_counts(self):
        for result in (self.direct, self.serial):
            self.assertEqual(len(result["case"]), 14)
            for (_, accepted), row in result["case"].items():
                self.assertEqual(row[:2], (1, 0 if result is self.direct else accepted + 1))

    def test_dspark(self):
        self.assertEqual(self.direct["dspark"], self.serial["dspark"])
        self.assertEqual(len(self.direct["dspark"]), 3)
        self.assertIn(self.direct["dspark"][2], (1, 2, 3))

    def test_host_feature_copy(self):
        other = records("direct", "1", "0", "0")
        self.assertEqual(other["case"], self.direct["case"])
        self.assertEqual(other["dspark"], self.direct["dspark"])

    def test_unique_fills_per_layer(self):
        self.assertEqual(self.direct["layer"], [(0, 5, 5, 0), (1, 5, 5, 0), (0, 5, 0, 5), (1, 5, 0, 5)])

    def test_control_promotion_and_backoff(self):
        self.assertEqual(self.direct["policy"], (2, 0, 3, 4, 0, 16, 2))


if __name__ == "__main__":
    unittest.main()
