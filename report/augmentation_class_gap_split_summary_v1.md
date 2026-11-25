# Виправлене порівняння добору: короткий висновок

## Протокол

Порівняння повторено на чотирьох фіксованих control/candidate split (effective split seeds 43–46; primary result seed 43 підтверджується provenance registry), із тими самими embeddings, класифікатором, class-specific gap rule та 30 random draws на кожний метод/бюджет. Помилку відповідності індексів усунуто: кожний selection індекс тепер перевіряється проти ID того самого candidate pool, на якому рахується оцінка.

Насичений бюджет 1 415 не включено у змагання методів: він відповідає всьому eligible pool. Значення нижче — описове середнє та SD лише за чотирма split; це не довірчі інтервали для генеральної сукупності. Monte Carlo перцентилі всередині окремого split описують випадкові добори, а не невизначеність між split.

## Результати на b=400

| Метод | MMD², середнє ± SD між split | Cε(1.2), середнє ± SD між split |
|---|---:|---:|
| CRAG only | 0.04886 ± 0.00060 | 0.5438 ± 0.0032 |
| Combined J | 0.03589 ± 0.00048 | 0.9520 ± 0.0037 |
| MMD-only | 0.03393 ± 0.00049 | 0.9310 ± 0.0054 |
| Coverage-only | 0.03609 ± 0.00051 | 0.9517 ± 0.0033 |
| Random pool | 0.03729 ± 0.00051 | 0.9384 ± 0.0038 |
| Random eligible | 0.03680 ± 0.00050 | 0.9312 ± 0.0032 |

На цьому протоколі Combined J та Coverage-only мають вище середнє покриття, а MMD-only — нижчий MMD за random. Це різні цілі, тож немає одного переможця для всіх метрик. Розриви невеликі порівняно з насиченням при більших бюджетах і ще не встановлюють загальної переваги методу добору.

## Порівняння з random усередині split

Для b=400 середній парний контраст (метод мінус random pool, усереднений за чотирма split):

| Метод | ΔMMD² | ΔCε(1.2) |
|---|---:|---:|
| Combined J | −0.00140 | +0.0136 |
| MMD-only | −0.00336 | −0.0074 |
| Coverage-only | −0.00120 | +0.0134 |

Усі чотири split показують той самий напрямок цих середніх контрастів, але чотири split — замало для надійного загального висновку. Наведені тут Monte Carlo інтервали можна переглянути в JSON по кожному split; їх не слід подавати як population CI.

## Статус gap detection

Class-specific CRAG LOO P90 порівнює користувацький клас із CRAG прикладами того самого класу. За поточною межею надійності eligible класами лишилися `open` і `geography_places`; цей результат збігається зі старим правилом на цьому наборі. `food` (11 CRAG / 107 analysis), `math_code` (9 / 251), `gaming` (6 / 28) та інші малі групи позначені `insufficient_data`, а не «прогалин немає». Отже, новий поріг виправляє геометричну порівнюваність, але не вирішує проблему малих класів.

## Інтерпретаційні межі

- Chatbot Arena тут є проксі загальних чат-запитів, не валідованим розподілом production RAG-запитів.
- Мітки контрольних/кандидатних прикладів передбачені класифікатором, навченим на CRAG; `open` домінує серед eligible кандидатів.
- Cε(1.2) чутливе до довільного порога; таблиці також мають повну криву покриття.
- Синтетичний відомий-gap тест є proof-of-concept для контрольованої генеративної суміші, не підтвердженням переваги на реальних даних.
- LLM-approved gold additions є попередніми; фактичні відповіді та URL-джерела незалежно не перевірені, людського review/RAG evaluation ще немає.

## Артефакти

- `report/augmentation_index_fixed_legacy_gap_v3/results.json` — виправлений індексний розрахунок із legacy gap rule.
- `report/augmentation_class_gap_corrected_v3/results.json` — class-specific gap rule, split seed 43.
- `report/augmentation_class_gap_split44_v1/results.json`
- `report/augmentation_class_gap_split45_v1/results.json`
- `report/augmentation_class_gap_split46_v1/results.json`
- `report/augmentation_class_gap_split_summary_v2.json` — чотирисplit зведення з ефективними split seeds.
- `report/augmentation_index_fix_comparison_v1.json` — порівняння старих збережених метрик із виправленими на тому самому split; random draw IDs у старому файлі не збережені, тому їх можна лише зіставити як агрегати.
- `report/augmentation_smallbudgets_v1/results.json` — бюджети 10/20/50 на seed 42.
- `report/augmentation_class_gap_corrected_v3/tables/paired_random_deltas.csv` — random draw contrasts для основного split.
- `report/augmentation_synthetic_gap_v3.json` — синтетичний known-gap proof-of-concept.
