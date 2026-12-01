import json
import tempfile
import unittest
from pathlib import Path

from meterwatch.demo import demo_meters, generate_meter, write_jira, write_knowledge_base
from meterwatch.demo.catalog import EVENTS, RULES
from meterwatch.demo.synthetic import LOG_SCENARIOS, NON_LOG_SCENARIOS


class SyntheticMeterTests(unittest.TestCase):
    def test_generation_is_deterministic(self):
        a = generate_meter("MTR1", seed=7, log_scenarios=("power_flapping",))
        b = generate_meter("MTR1", seed=7, log_scenarios=("power_flapping",))
        self.assertEqual(json.dumps(a.payload), json.dumps(b.payload))

    def test_every_scenario_is_recorded_in_ground_truth(self):
        export = generate_meter("MTR2", seed=3, log_scenarios=LOG_SCENARIOS, non_log_scenarios=NON_LOG_SCENARIOS, days=30)
        recorded = {item.scenario for item in export.anomalies}
        self.assertEqual(recorded, set(LOG_SCENARIOS) | set(NON_LOG_SCENARIOS))

    def test_export_matches_head_end_format(self):
        record = generate_meter("MTR3", seed=1).payload[0]
        self.assertEqual(record["COSEM Logical Device Name"], "MTR3")
        self.assertEqual(record["Product"], "VOLTA")
        timestamp, label = record["Standard Event Log"][0]
        self.assertRegex(timestamp, r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}:\d{2}$")
        code = int(label.split(":", 1)[0])
        self.assertIn(code, EVENTS)

    def test_healthy_demo_meter_has_no_anomaly(self):
        meters = {spec["meter_id"]: export for spec, export in demo_meters()}
        self.assertEqual(meters["MTR1000000000104"].anomalies, [])
        self.assertTrue(all(meters[m].anomalies for m in meters if m != "MTR1000000000104"))

    def test_unknown_scenario_is_rejected(self):
        with self.assertRaises(ValueError):
            generate_meter("MTR4", log_scenarios=("not_a_scenario",))


class SyntheticKnowledgeTests(unittest.TestCase):
    def test_knowledge_base_and_jira_formats(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = write_knowledge_base(Path(tmp) / "kb")
            rules = json.loads((raw / "rules.json").read_text(encoding="utf-8"))
            self.assertEqual(len(rules), len(RULES))
            self.assertTrue(all("requirement" in rule and "citation" in rule for rule in rules))
            events = json.loads((raw / "events.json").read_text(encoding="utf-8"))
            self.assertEqual(sum(len(rows) for rows in events.values()), len(EVENTS))
            paths = write_jira(Path(tmp) / "jira", count=12)
            header = paths[0].read_text(encoding="utf-8").splitlines()[0]
            self.assertIn("Issue key", header)
            self.assertIn("METERVOLTA-", paths[1].read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
