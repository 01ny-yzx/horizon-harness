"""Model menu choices must keep the original connection and model identity."""
import unittest
from copy import deepcopy

from tui import model_menu


def model(connection: str, name: str, *, configured: bool = True) -> dict:
    return {'id': f'{connection}:{name}', 'connection_id': connection, 'provider': connection,
            'model': name, 'configured': configured}


class ModelMenuTests(unittest.TestCase):
    def test_saved_models_prioritize_current_within_brand_and_exclude_missing_keys(self):
        recent = [model('alibaba', 'common'), model('alibaba-cn', 'other'),
                  model('alibaba-cn', 'common'), model('openai', 'gpt'),
                  model('custom', 'offline', configured=False)]
        selected = {'connection_id': 'alibaba-cn', 'model': 'common'}
        original = deepcopy(recent)
        rows = model_menu.saved_model_rows(recent, selected, str)
        self.assertEqual([row['id'] for row in rows],
                         ['openai:gpt', 'alibaba-cn:common', 'alibaba:common', 'alibaba-cn:other', '__add_model__'])
        self.assertEqual([row['label'] for row in rows[:3]],
                         ['  OpenAI · gpt', '✓ Qwen · common', '  Qwen · common'])
        self.assertEqual(recent, original)

    def test_no_saved_models_skips_the_saved_models_picker(self):
        recent = [model('deepseek', 'demo', configured=False)]
        self.assertEqual(model_menu.saved_model_rows(recent, recent[0], str), [])

    def test_provider_groups_keep_configured_regions_and_mark_only_the_selected_pair(self):
        catalog = [model('alibaba-cn', 'shared'), model('alibaba', 'beta'), model('alibaba', 'Apple'),
                   model('alibaba', 'shared'), model('custom', 'unused', configured=False),
                   model('openai', 'demo', configured=False)]
        selected = {'connection_id': 'alibaba', 'model': 'shared'}
        original = deepcopy(catalog)
        rows = model_menu.provider_rows(catalog, selected, str)
        self.assertEqual([row['id'] for row in rows],
                         ['openai:demo', 'alibaba:shared', 'alibaba-cn:shared', '__custom__'])
        self.assertEqual([row['label'] for row in rows[:3]],
                         ['  OpenAI', '✓ Qwen  · 已配置', '  Qwen  · 已配置'])
        choices = model_menu.model_choices(rows[1]['_models'], selected)
        self.assertEqual([item['label'] for item in choices], ['✓ shared', '  Apple', '  beta'])
        self.assertEqual(model_menu.model_choices(rows[2]['_models'], selected)[0]['label'], '  shared')
        self.assertEqual(catalog, original)
