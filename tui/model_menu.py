"""A small provider menu over the full compatible-model catalog."""
from collections.abc import Callable
from typing import TypedDict


class ModelSelection(TypedDict):
    connection_id: str
    model: str


class CatalogModel(ModelSelection):
    id: str
    provider: str
    configured: bool


# Regional endpoints share a brand; prefer an existing selection/configuration.
FEATURED_GROUPS = (
    ('OpenAI', ('openai',)),
    ('DeepSeek', ('deepseek',)),
    ('Qwen', ('alibaba-cn', 'alibaba')),
    ('Kimi', ('moonshotai-cn', 'moonshotai')),
    ('GLM', ('zhipuai', 'zai')),
    ('Doubao', ('volcengine',)),
    ('StepFun', ('stepfun', 'stepfun-ai')),
    ('MiMo', ('xiaomi',)),
)
PROVIDER_NAMES = {key: brand for brand, keys in FEATURED_GROUPS for key in keys}
PROVIDER_ORDER = {key: rank for rank, (_, keys) in enumerate(FEATURED_GROUPS) for key in keys}


def visible_provider_ids(groups: dict[str, list[CatalogModel]], current_id: str) -> set[str]:
    visible = {key for key, rows in groups.items() if key == current_id or any(row.get('configured') for row in rows)}
    for _, keys in FEATURED_GROUPS:
        available = [key for key in keys if key in groups]
        if not available or any(key in visible for key in available):
            continue
        visible.add(available[0])
    return visible


def _is_selected(row: CatalogModel, selected: ModelSelection) -> bool:
    return row['connection_id'] == selected['connection_id'] and row['model'] == selected['model']


def saved_model_rows(recent: list[CatalogModel], selected: ModelSelection, tr: Callable[[str], str]) -> list[dict]:
    rows = []
    for row in recent:
        if not row.get('configured'):
            continue
        key = row['connection_id']
        current = _is_selected(row, selected)
        brand = PROVIDER_NAMES.get(key, row['provider'])
        rows.append({**row, 'current': current,
                     'label': ('✓ ' if current else '  ') + brand + ' · ' + row['model']})
    rows.sort(key=lambda row: (PROVIDER_ORDER.get(row['connection_id'], len(PROVIDER_ORDER)), not row['current']))
    if rows:
        rows.append({'id': '__add_model__', 'label': tr('＋ 添加模型')})
    return rows


def provider_rows(models: list[CatalogModel], selected: ModelSelection, tr: Callable[[str], str]) -> list[dict]:
    groups: dict[str, list[CatalogModel]] = {}
    for row in models:
        groups.setdefault(row['connection_id'], []).append(row)

    rows = []
    visible = visible_provider_ids(groups, selected['connection_id'])
    for key, group in groups.items():
        if key not in visible:
            continue
        name = PROVIDER_NAMES.get(key, group[0]['provider'])
        current = key == selected['connection_id']
        choices = [{**row, 'provider': name} for row in group]
        choices.sort(key=lambda row: (row['model'] != selected['model'], row['model'].casefold()))
        label = ('✓ ' if current else '  ') + name
        if choices[0]['configured']:
            label += '  · ' + tr('已配置')
        rows.append({**choices[0], '_models': choices, 'current': current, 'label': label})
    rows.sort(key=lambda row: (PROVIDER_ORDER.get(row['connection_id'], len(PROVIDER_ORDER)),
                               not row['current'], not row['configured'], row['provider'].casefold()))
    rows.append({'id': '__custom__', 'label': tr('＋ 自定义服务'), 'configured': False})
    return rows


def model_choices(models: list[CatalogModel], selected: ModelSelection) -> list[dict]:
    return [{**item, 'label': ('✓ ' if _is_selected(item, selected) else '  ') + item['model']}
            for item in models]
