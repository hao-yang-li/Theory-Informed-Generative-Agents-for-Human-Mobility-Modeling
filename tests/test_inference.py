import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from query_behavior_priors import get_agent_type_key, infer, infer_one, parameters_from_record, parse_reply
from situational_context import CONTEXTS, configure_context, render_prompts, templates_for
from utils import LLM, generation_settings


PROFILE = dict(sex="Female", age_group="18 to 60 years", race="White", industry="Information",
               CBG="360610000001", home_cbg_edu="High", home_cbg_income_level="Low")
PREFS = {"income": dict(High=1.2, Medium=1, Low=.8), "race": dict(White=1, Black=.9, Other=1.1)}
REGULAR = {"scores": [.75] * 6, "probs": [.8] * 6, "cbg_preferences": PREFS}


def config(name=None):
    return dict(simulation=dict(num_steps=50, city_name="NYC", num_workers=1),
                paths=dict(policy_functions="priors.json", output_dir="simulation-output"),
                llm_generation=dict(provider="anthropic", model_name="test-model"),
                situational_context=dict(file=str(CONTEXTS / name / "context.json") if name else None))


def replies(event=False, alpha=False):
    return [("change = [2, 0, 1, 1, 1, 1]" if event else f"scores = {REGULAR['scores']}"),
            f"cbg_preferences = {PREFS!r}",
            "exploration_probs = " + str([2, 0, .5, 1, 1, 1] if event else REGULAR["probs"]) +
            ("\nalpha_multiplier = 1.5" if alpha or event else "")]


class InferenceTests(unittest.TestCase):
    def test_regular_templates_and_three_calls(self):
        for alpha in (False, True):
            templates = templates_for(infer_alpha=alpha)
            prompts = render_prompts(templates, PROFILE, [.1] * 6)
            self.assertEqual("alpha_multiplier" in prompts[2], alpha)
            self.assertNotIn("<<", "".join(prompts))
            for band in ("1 to 4", "5 to 9", "10 to 14", "15 to 19", "20 to 24", ">= 25"):
                self.assertIn("S " + ("= " if band[0].isdigit() else "") + band, prompts[2])
            self.assertIn("No value is needed for S = 0", prompts[2])
            client = Mock()
            client.generate.side_effect = replies(alpha=alpha)
            row = infer_one(get_agent_type_key(PROFILE), PROFILE, [.1] * 6, templates, client, alpha)
            self.assertEqual(client.generate.call_count, 3)
            self.assertEqual(row.get("alpha"), 3 if alpha else None)
            self.assertEqual(row["probs"], REGULAR["probs"])

    def test_event_prompts_schedule_and_relative_weights(self):
        for name, text, window in (("Manhattan-pandemic", "A new contagious virus", None),
                                    ("Manhattan-storm", "A coastal storm", [36, 42])):
            cfg = configure_context(config(name))
            self.assertEqual(configure_context(cfg), cfg)
            ctx = cfg["_context"]
            self.assertEqual(ctx["event_steps_0_based"], window)
            self.assertEqual(ctx["event_mode"], "splice" if window else "whole_week")
            self.assertEqual(cfg["paths"]["regular_policy_functions"], "priors.json")
            prompts = render_prompts(templates_for(ctx), PROFILE, [.1] * 6)
            self.assertTrue(all(text in p for p in prompts))
            self.assertIn("change", prompts[0])
            self.assertIn("one multiplier for each", prompts[2])
            client = Mock()
            client.generate.side_effect = replies(event=True)
            result = infer_one(get_agent_type_key(PROFILE), PROFILE, [.1] * 6,
                               templates_for(ctx), client, regular=REGULAR)
            self.assertEqual(result["scores"], [1.5, 0, .75, .75, .75, .75])
            self.assertEqual(result["probs"], [1., 0., .4, .8, .8, .8])
            self.assertEqual(result["alpha_multiplier"], 1.5)
            self.assertNotIn("alpha", result)
        cfg = config("Manhattan-storm")
        cfg["simulation"]["num_steps"] = 40
        with self.assertRaisesRegex(ValueError, "window"):
            configure_context(cfg)

    def test_parameter_records_and_literal_replies(self):
        self.assertEqual(parameters_from_record(REGULAR), REGULAR)
        for code in ("scores = list(range(6))", "scores = [1]\nprint(scores)", "unused = [1]",
                     "scores = [1]\nscores = [0]"):
            with self.assertRaises(ValueError):
                parse_reply(code, ["scores"])
        with self.assertRaisesRegex(ValueError, "no inferred"):
            parameters_from_record(REGULAR, require_alpha=True)
        with self.assertRaises(ValueError):
            parameters_from_record(dict(REGULAR, probs=[True] * 6))

    def test_provider_payloads(self):
        for p in ("google", "openrouter", "anthropic", "openai"):
            s = generation_settings({"llm_generation": dict(provider=p, model_name="test")})
            _, _, body = LLM(s, "offline-example").request_parts("prompt")
            self.assertNotIn("temperature", str(body))
            self.assertNotIn("thinking", str(body))
        cfg = config()
        cfg["llm_generation"].update(provider="openrouter", model_options={"test-model": {
            "temperature": 1, "thinking": True, "routing": {"order": ["alibaba"], "allow_fallbacks": False},
            "top_k": 20, "top_p": .95, "seed": 1}})
        _, _, body = LLM(generation_settings(cfg), "offline-example").request_parts("P")
        self.assertEqual(body["reasoning"], {"enabled": True})
        self.assertEqual(body["provider"]["order"], ["alibaba"])
        self.assertFalse(body["provider"]["allow_fallbacks"])
        self.assertEqual(body["top_k"], 20)
        for p, setting, field in (("openai", "low", "reasoning_effort"),
                                  ("anthropic", {"type": "adaptive"}, "thinking"),
                                  ("google", {"thinkingBudget": 0}, "thinkingConfig")):
            _, _, body = LLM({"provider": p, "model_name": "test", "max_tokens": 32, "thinking": setting,
                              "temperature": 0}, "offline-example").request_parts("P")
            choices = body.get("generationConfig", body)
            self.assertEqual(choices[field], setting)
            self.assertEqual(choices["temperature"], 0)

    def test_resume_and_event_dependency(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = config()
            data = {"agent_profiles": [PROFILE], "cbg_profiles": [dict(census_block_group=PROFILE["CBG"],
                                                                      industry_counts={"retail": 1})]}
            for name, rows in data.items():
                path = root / (name + ".json")
                path.write_text(json.dumps(rows))
                cfg["paths"][name] = str(path)
            cfg["paths"]["policy_functions"] = str(root / "priors.json")
            with patch("query_behavior_priors.local_client") as mock_client:
                mock_client.return_value.generate.side_effect = replies()
                infer(cfg)
                self.assertEqual(mock_client.return_value.generate.call_count, 3)
                mock_client.reset_mock()
                infer(cfg)
                mock_client.assert_not_called()
                cfg["inference"] = {"infer_alpha": True}
                with self.assertRaisesRegex(ValueError, "Cache settings"):
                    infer(cfg)
                mock_client.assert_not_called()
                cfg.pop("inference")
                cfg["situational_context"] = config("Manhattan-storm")["situational_context"]
                mock_client.return_value.generate.side_effect = replies(event=True)
                event_path = infer(cfg)
                event = json.loads(event_path.read_text())[0]
                self.assertEqual(event["alpha_multiplier"], 1.5)
                self.assertEqual(event["scores"][0], 1.5)


if __name__ == "__main__":
    unittest.main()
