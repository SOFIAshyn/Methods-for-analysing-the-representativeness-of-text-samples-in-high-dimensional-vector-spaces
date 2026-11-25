# Звіти та результати експериментів

Каталог містить виходи експериментів з доповнення еталонного CRAG (2 706 запитів)
запитами з резерву Chatbot Arena. **Важкі виходи прогонів не зберігаються в git** —
вони відтворюються з фіксованих seed командами нижче. У git лишаються тільки
зведення (маленькі агрегати з головними числами).

## Що в git (зведення)

| Файл | Що містить |
|---|---|
| `augmentation_common_clusters_v2_summary/` | Головне зведення кластерного експерименту v2: HTML-сторінка з графіками + `aggregated_metrics.json` (3 бюджети × 6 методів, mean±SD по 3 поділах) + `suitability_filtered_selections.json` |
| `augmentation_class_gap_split_summary_v1.md` | Описове зведення класового підходу по 4 поділах |
| `augmentation_class_gap_split_summary_v2.json` | Машинозчитувані числа того ж |
| `figures/` | Окремі фігури загального звіту (drift, MMD по класах) |

Детальний опис методики, результатів і обмежень — `docs/review_experiments.md`.

## Прогони (поза git, відтворюються)

### Кластерний підхід v2 (основний, методика зафіксована 20.11.2026)

Спільні KMeans-кластери G+U (k=60), добір з gap-кластерів, нормована ціль
J = α·MMD/MMD₀ + (1−α)·Q/Q₀, swap-рефайнмент, k-center бейзлайн, λ/α-абляції,
zero-CRAG кластери. Поділи 43/44/45 — описова перевірка чутливості (один зріз
резерву, не незалежні повтори).

```bash
# b=400, без фільтра (повторити з --split-seed 44 / 45)
.venv/bin/python src/augmentation/common_clusters.py --budgets 400 --random-runs 5 \
  --seed 42 --split-seed 43 --output-dir report/augmentation_common_clusters_v2_split43

# b=100 і b=200: --budgets 100 / 200, вихід ..._b100_split43 / ..._b200_split43

# з фільтром RAG-придатності (вилучає unsuitable кандидатів з пулу):
#   додати --suitability-filter lenient, вихід ..._filtered_*
```

Вимагає `data/interim/augmentation/reserve_embeddings.npz` (кеш embeddings;
створюється `src/augmentation/embed_reserve.py`, потрібен OPENAI_API_KEY).

### Класовий підхід (13 класів, class-specific LOO-P90 пороги)

`src/augmentation/run.py` → `augmentation_class_gap_corrected_v3` (split 43) та
`augmentation_class_gap_split{44,45,46}_v1`. Команди відтворення — у коментарях
заголовка `src/augmentation/run.py`.

### LLM-суддя RAG-придатності (дані в data/processed/, поза git)

```bash
env -u ANTHROPIC_BASE_URL -u ANTHROPIC_AUTH_TOKEN sh -c 'set -a; source .env; set +a; \
  .venv/bin/python src/augmentation/judge_selected_queries.py --run --max-cost-usd 8'
env -u ANTHROPIC_BASE_URL -u ANTHROPIC_AUTH_TOKEN sh -c 'set -a; source .env; set +a; \
  .venv/bin/python src/augmentation/judge_full_pool.py --run --max-cost-usd 15'
```
