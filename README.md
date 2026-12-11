# Методи аналізу репрезентативності текстових вибірок у багатовимірних векторних просторах

Програмна реалізація магістерської роботи (ЛНУ імені Івана Франка, факультет прикладної
математики та інформатики, кафедра інформаційних систем, 2026).

Роботу присвячено оцінюванню **репрезентативності еталонної вибірки текстових запитів**,
на якій перевіряють системи генерації з доповненим пошуком (ГДП, RAG). Якщо еталонна
вибірка відрізняється від реального потоку запитів, метрики системи не відображають її
справної якості. Запропоновано систему критеріїв, яка поєднує порівняння розподілів у
лексичному та семантичному просторах з аналізом покриття користувацьких запитів,
виявляє недостатньо представлені тематичні класи і кластери, а добір доповнень зведено
до мінімізації комбінованої цільової функції за заданих квот груп — жадібним алгоритмом
з інкрементним перерахунком.

Методику апробовано на наборі [**CRAG**](https://huggingface.co/datasets/Quivr/CRAG) —
Комплексному наборі даних для оцінювання систем ГДП ([Quivr/CRAG](https://huggingface.co/datasets/Quivr/CRAG))
та корпусі розмов платформи [**Chatbot Arena**](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations)
([lmsys/chatbot_arena_conversations](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations)).
Доповнення за кластерним критерієм
з квотою 400 запитів підвищило частку покритих запитів контрольної вибірки з **54,5 % до
95,9 %** (на рівні половини середнього квадрата відстані, МСР2 = 0,03367); подібного
результату випадковий добір досягає лише за 1,5–2 тисячі доповнень. Перестановковий
двовибірковий тест і змагальна валідація (AUC 0,986 проти 0,997 у початковому порівнянні)
підтвердили статистичну значущість розбіжності розподілів і ефективність адаптації.

## Структура репозиторію

```text
.
├── src/
│   ├── data_processing/        # завантаження й підготовка даних, векторні представлення
│   │   ├── tracing_data_processing/   # завантаження розмов Chatbot Arena
│   │   ├── gold_set_processing/       # семплінг, фільтрація англомовних, поділ підкласів
│   │   └── generate_embeddings/       # TF–IDF та OpenAI embedding-представлення
│   ├── drift/                  # вимірювання зсуву та адаптація еталонної вибірки
│   │   ├── measure_drift.py · mmd.py · coverage.py · find_gaps.py
│   │   ├── adversarial_validation.py  # змагальна валідація
│   │   ├── sample_candidates.py · greedy_select.py · draft_gold.py
│   │   └── judge_drafts.py · repair_drafts.py · build_reviewed_gold.py
│   ├── augmentation/           # експерименти з доповнення вибірки
│   │   ├── common_clusters.py · gaps.py · selection.py
│   │   ├── synthetic_gap_experiment.py · compare_index_fix.py
│   │   └── summarize_splits.py · report.py
│   ├── eval/                   # оцінювання ГДП-систем
│   └── report/                 # побудова рисунків для звітів і роботи
├── notebooks/
│   ├── analysis/               # звіт про зсув розподілів
│   ├── exploration/            # дослідження наборів CRAG і Chatbot Arena
│   └── visualization/          # UMAP-візуалізації, порівняння представлень
├── tests/                      # тести методів drift- та augmentation-модулів
├── report/                     # підсумки експериментів і рисунки (report/README.md)
├── docs/                       # опис конвеєра, огляди, презентація
├── data/                       # raw / interim / processed — не зберігається в git (data/README.md)
├── thesis/                     # джерела та матеріали магістерської роботи (лише локально)
├── pyproject.toml
└── README.md
```

## Встановлення

Python 3.10+. Створіть віртуальне середовище та встановіть проєкт:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
```

Скопіюйте `.env.example` у `.env` і додайте лише ті ключі, які потрібні для вашого
етапу (OpenAI для embedding-ів і ВММ-оцінювача, Anthropic для LLM-суддівства).
`.env` і API-ключі не зберігаються в git.

> `requirements.txt` — історичний експорт середовища з платформозалежними URL;
> для кросплатформеного встановлення краще `pip install -e ".[test]"`.

## Дані

Сирі та проміжні дані навмисно не зберігаються в git — див.
[`data/README.md`](data/README.md): JSON-дампи [CRAG](https://huggingface.co/datasets/Quivr/CRAG)
та [Chatbot Arena](https://huggingface.co/datasets/lmsys/chatbot_arena_conversations) у `data/raw/`,
embedding-и та згенеровані звіти у `data/processed/`. Машино-залежні шляхи зібрано в
`src/data_processing/constants.py`.

З кожним експериментом фіксується походження результатів: набір даних і версія,
передобробка, модель представлення, параметри методу, випадкове зерно й дата.

## Використання

Команди запускають з кореня репозиторію; кожен етап потребує результатів попереднього.

```bash
# 1. Завантаження даних Chatbot Arena
python src/data_processing/tracing_data_processing/download_chatbot_arena_dataset.py

# 2. Підготовка вибірок
python src/data_processing/gold_set_processing/sample_chatbot_arena.py
python src/data_processing/gold_set_processing/filter_english_only.py
python src/data_processing/gold_set_processing/split_open_subcategories.py
python src/data_processing/gold_set_processing/predict_chatbot_arena_subclass.py

# 3. Векторні представлення (OpenAI-embedding-и потребують ключа API)
python src/data_processing/generate_embeddings/generate_tfidf_embeddings.py
python src/data_processing/generate_embeddings/generate_open_ai_embeddings.py

# 4. Аналіз зсуву та добір доповнень
python src/drift/measure_drift.py
python src/drift/find_gaps.py --k 60 --top 25
python src/drift/sample_candidates.py --budget 500
python src/drift/draft_gold.py --no-llm
python src/drift/adversarial_validation.py
```

Додаткові методи — `src/drift/mmd.py`, `coverage.py`, `greedy_select.py`,
`compare_selection.py`; інтерфейс анотування — `src/drift/annotation_ui/`;
оцінювання ГДП — `src/eval/`. Експерименти з доповнення запускатись командами з
`report/README.md` (наприклад, `python -m src.augmentation.run`).

## Ноутбуки та звіти

- [`notebooks/analysis/drift_report.ipynb`](notebooks/analysis/drift_report.ipynb) — звіт про зсув розподілів
- [`notebooks/exploration/`](notebooks/exploration/) — дослідження CRAG і Chatbot Arena
- [`notebooks/visualization/`](notebooks/visualization/) — UMAP та порівняння просторів

Підсумки експериментів — у [`report/README.md`](report/README.md); опис конвеєра та
огляди — у [`docs/`](docs/).

## Тести

```bash
python -m pytest tests/
```

## Основні результати

1. **Правильність окремих записів не гарантує репрезентативності вибірки.** Аналіз
    початкових даних (2706 еталонних записів CRAG та 2910 запитів аналітичної
    вибірки Chatbot Arena загальним обсягом 6032 запити, з них 1536 контрольних)
    показав, що формально правильний еталонний набір може суттєво зміщуватись
    щодо реальних звернень користувачів.
2. **Доповнення за кластерним критерієм найефективніше.** За квоти 400 запитів
    частка покритих запитів контрольної вибірки зросла з **54,5 % до 95,9 %**
    (МСР2 = 0,03367); за покриттям добір переважив випадковий приблизно в 5 разів —
    випадковий добір досягає подібного результату лише за 1,5–2 тисячі доповнень.
    Основну частину покращення дають доповнення в недостатньо представлені групи
    за правильного розподілу квот, що підтвердив контрольований синтетичний
    експеримент.
3. **Компроміс обсягу та якості.** Зростання квоти дає виграш і з ростом обсягу,
    але локальне покриття змінює контрольні показники незначно: вилучення
    400 доповнень знижує покриття з 76–80 % до 48–59 %.
4. **Адаптований набір зберігає якість.** Із 434 чернеток (2812 джерельних
    пар CRAG) узгодженість і семантична близькість до еталону навіть вищі
    (косинусна 0,732 проти 0,550; МСР2 0,0449 проти 0,0481), змагальна валідація
    AUC 0,986 проти 0,997 у початковому порівнянні — адаптація зменшує розбіжність
    без exact-match витоку.

## Як читати результати

Високе значення AUC змагальної валідації означає, що класифікатор розрізняє вибірки —
тобто еталонний набір зміщений відносно реального потоку запитів. Усі наведені числа —
протоколозалежні діагностики, а не абсолютні твердження про якість: порівняння
виконано з контролем витоку даних (див. `src/drift/adversarial_validation.py` та
примітки в `report/`). Результати ВММ-оцінювача розглянуто як попередні й не
ототожнено з експертною перевіркою; повний висновок — у тексті роботи.

## Магістерська робота

Повний текст роботи: [`thesis/exports/Petryshyn-mahistr.pdf`](thesis/exports/Petryshyn-mahistr.pdf).
Джерела тексту (LaTeX, DOCX),
презентація, список правок і нотатки збирання зберігаються локально в `thesis/`
й до git не включаються.
