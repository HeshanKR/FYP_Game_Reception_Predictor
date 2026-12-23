# Exploratory Data Analysis: `games.csv` (FronkonGames/steam-games-dataset)
**Source:** Hugging Face, `FronkonGames/steam-games-dataset` (MIT licence per the repo page). The file is a scraped copy of Steam store pages.

The page claims about 124k rows and 41 columns. The notebook **discovers the columns first** and maps them to roles, so a renamed column does not break it. Any section whose role is missing is skipped.

**Known issue handled in section 2:** the header of this file has 39 names for 40 data fields (`Discount` and `DLC count` are glued together), which labels every later column one position off. The notebook repairs the header before loading.

**Questions this notebook answers**
1. What columns exist, and is the header aligned with the data?
2. How many rows are real games (not playtests, demos, soundtracks or empty placeholders)?
3. How many games have enough reviews for a label, and what is the class balance under different rules?
4. Which columns are post-launch (leakage)?
5. How long is the description text?
6. Release-year coverage, developer clustering, and overlap with the project's current Steam data.

Safety: URL and e-mail columns are **not loaded**. Open the CSV with pandas only (not Excel), and do not click links from the data.


## 1. Setup


`In [23]`

```python
import os, re, csv, warnings
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
pd.set_option('display.max_columns', 100)
pd.set_option('display.width', 200)
pd.set_option('display.max_colwidth', 60)
plt.rcParams['figure.figsize'] = (9, 4.5)

LOCAL_PATH = 'games.csv'          # path to the downloaded file
LOAD_ROWS = None                  # e.g. 20_000 for a quick trial, None = everything
PROJECT_STEAM_PATH = r'C:\Users\3214h\Documents\fyp-steam-reception\data\raw\Dataset-2.csv'         # optional: path to the project's current Steam data (csv or parquet) for the overlap check
PROJECT_STEAM_ID_COL = 'appid'       # optional: its id column name (e.g. 'appid')

assert os.path.exists(LOCAL_PATH), f'{LOCAL_PATH} not found. Download games.csv first.'
print(LOCAL_PATH, '|', round(os.path.getsize(LOCAL_PATH) / 1e6, 1), 'MB')
```

**Output:**

```
games.csv | 401.1 MB
```


## 2. Schema discovery and header check


`In [2]`

```python
# This file's header has 39 names but each data row has 40 fields: the header glues 'Discount' and
# 'DLC count' into one name ('DiscountDLC count'). Everything after that point is then labelled one column off.
with open(LOCAL_PATH, newline='', encoding='utf-8', errors='replace') as f:
    rd = csv.reader(f)
    header = next(rd)
    widths = pd.Series([len(r) for _, r in zip(range(2000), rd)]).value_counts()
print('header fields:', len(header))
print('fields per data row (first 2000 rows):', widths.to_dict())

FIXED = list(header)
if 'DiscountDLC count' in FIXED and widths.idxmax() == len(header) + 1:
    i = FIXED.index('DiscountDLC count')
    FIXED[i:i+1] = ['Discount', 'DLC count']
    print('Repaired header: split "DiscountDLC count" into "Discount" and "DLC count".')
elif widths.idxmax() != len(header):
    print('WARNING: header and data widths differ and the known repair does not apply. Column names may be shifted.')
assert len(FIXED) == widths.idxmax(), 'Header still does not match the data width. Stop and inspect the file by eye.'

peek = pd.read_csv(LOCAL_PATH, skiprows=1, names=FIXED, nrows=5, index_col=False)
print(len(peek.columns), 'columns')
print(list(peek.columns))
peek.T
```

**Output:**

```
header fields: 39
fields per data row (first 2000 rows): {40: 2000}
Repaired header: split "DiscountDLC count" into "Discount" and "DLC count".
40 columns
['AppID', 'Name', 'Release date', 'Estimated owners', 'Peak CCU', 'Required age', 'Price', 'Discount', 'DLC count', 'About the game', 'Supported languages', 'Full audio languages', 'Reviews', 'Header image', 'Website', 'Support url', 'Support email', 'Windows', 'Mac', 'Linux', 'Metacritic score', 'Metacritic url', 'User score', 'Positive', 'Negative', 'Score rank', 'Achievements', 'Recommendations', 'Notes', 'Average playtime forever', 'Average playtime two weeks', 'Median playtime forever', 'Median playtime two weeks', 'Developers', 'Publishers', 'Categories', 'Genres', 'Tags', 'Screenshots', 'Movies']
```

```
                                                                                      0                                                            1  \
AppID                                                                           2539430                                                       496350   
Name                                                         Black Dragon Mage Playtest                        Supipara - Chapter 1 Spring Has Come!   
Release date                                                                Aug 1, 2023                                                 Jul 29, 2016   
Estimated owners                                                                  0 - 0                                                    0 - 20000   
Peak CCU                                                                              0                                                            0   
Required age                                                                          0                                                            0   
Price                                                                               0.0                                                         5.24   
Discount                                                                              0                                                           65   
DLC count                                                                             0                                                            0   
About the game                                                                      NaN  Springtime, April: when the cherry trees come into full ...   
Supported languages                                                                  []                                                  ['English']   
Full audio languages                                                                 []                                                           []   
Reviews                                                                             NaN                                                          NaN   
Header image                https://shared.akamai.steamstatic.com/store_item_assets/...  https://shared.akamai.steamstatic.com/store_item_assets/...   
Website                                                                             NaN                               http://mangagamer.org/supipara   
Support url                                                                         NaN                                        http://mangagamer.com   
Support email                                                                       NaN                                       support@mangagamer.com   
Windows                                                                            True                                                         True   
Mac                                                                               False                                                        False   
Linux                                                                             False                                                        False   
Metacritic score                                                                      0                                                            0   
Metacritic url                                                                      NaN                                                          NaN   
User score                                                                            0                                                            0   
Positive                                                                              0                                                          252   
Negative                                                                              0                                                            3   
Score rank                                                                          NaN                                                          NaN   
Achievements                                                                          0                                                            0   
Recommendations                                                                       0                                                          231   
Notes                                                                               NaN                                                          NaN   
Average playtime forever                                                              0                                                            8   
Average playtime two weeks                                                            0                                                            0   
Median playtime forever                                                               0                                                            8   
Median playtime two weeks                                                             0                                                            0   
Developers                                                                          NaN                                                       minori   
Publishers                                                                          NaN                                                   MangaGamer   
Categories                                                                          NaN  Single-player,Steam Trading Cards,Steam Cloud,Family Sha...   
Genres                                                                              NaN                                                    Adventure   
Tags                                                                                NaN                            Adventure,Visual Novel,Anime,Cute   
Screenshots                 https://shared.akamai.steamstatic.com/store_item_assets/...  https://shared.akamai.steamstatic.com/store_item_assets/...   
Movies                                                                              NaN                                                          NaN   

                                                                                      2                                                            3  \
AppID                                                                           1034400                                                      3292190   
Name                                                  Mystery Solitaire The Black Raven                                  버튜버 파라노이아 - Vtuber Paranoia   
Release date                                                                May 6, 2019                                                 Oct 31, 2024   
Estimated owners                                                              0 - 20000                                                    0 - 20000   
Peak CCU                                                                              0                                                            1   
Required age                                                                          0                                                            0   
Price                                                                              4.99                                                         8.99   
Discount                                                                              0                                                            0   
DLC count                                                                             0                                                            1   
About the game              Immerse yourself in the most beloved, mystical and entra...  synopsis 'Hello, I'm Hiyoro, a new YouTuber!' It's been ...   
Supported languages                          ['English', 'French', 'German', 'Russian']                                                   ['Korean']   
Full audio languages                                                                 []                                                   ['Korean']   
Reviews                                                                             NaN                                                          NaN   
Header image                https://shared.akamai.steamstatic.com/store_item_assets/...  https://shared.akamai.steamstatic.com/store_item_assets/...   
Website                                           https://www.facebook.com/8FloorGames/                                                          NaN   
Support url                                        https://www.facebook.com/8FloorGames                                                          NaN   
Support email                                                        support@8floor.net                                        yujingamesc@gmail.com   
Windows                                                                            True                                                         True   
Mac                                                                                True                                                        False   
Linux                                                                             False                                                        False   
Metacritic score                                                                      0                                                            0   
Metacritic url                                                                      NaN                                                          NaN   
User score                                                                            0                                                            0   
Positive                                                                             21                                                            0   
Negative                                                                              3                                                            0   
Score rank                                                                          NaN                                                          NaN   
Achievements                                                                          0                                                           19   
Recommendations                                                                       0                                                            0   
Notes                                                                               NaN  The game includes the following elements. 1. General Mat...   
Average playtime forever                                                              0                                                            0   
Average playtime two weeks                                                            0                                                            0   
Median playtime forever                                                               0                                                            0   
Median playtime two weeks                                                             0                                                            0   
Developers                                                                  Somer Games                                                        유진게임즈   
Publishers                                                                       8floor                                                        유진게임즈   
Categories                                                 Single-player,Family Sharing              Single-player,Steam Achievements,Family Sharing   
Genres                                                                           Casual                                      Casual,Indie,Simulation   
Tags                        Casual,Card Game,Solitaire,Puzzle,Hidden Object,2D,Color...                                                          NaN   
Screenshots                 https://shared.akamai.steamstatic.com/store_item_assets/...  https://shared.akamai.steamstatic.com/store_item_assets/...   
Movies                                                                              NaN                                                          NaN   

                                                                                      4  
AppID                                                                           3631080  
Name                                                                      Maze Quest VR  
Release date                                                               Apr 24, 2025  
Estimated owners                                                              0 - 20000  
Peak CCU                                                                              0  
Required age                                                                          0  
Price                                                                              4.99  
Discount                                                                              0  
DLC count                                                                             0  
About the game              Its not just a Maze; its a Quest! Enter the captivating ...  
Supported languages                                                         ['English']  
Full audio languages                                                        ['English']  
Reviews                                                                             NaN  
Header image                https://shared.akamai.steamstatic.com/store_item_assets/...  
Website                                     https://www.realityexpanded.com/books-games  
Support url                                             https://www.realityexpanded.com  
Support email                                               support@realityexpanded.com  
Windows                                                                            True  
Mac                                                                               False  
Linux                                                                             False  
Metacritic score                                                                      0  
Metacritic url                                                                      NaN  
User score                                                                            0  
Positive                                                                              0  
Negative                                                                              0  
Score rank                                                                          NaN  
Achievements                                                                          0  
Recommendations                                                                       0  
Notes                                                                               NaN  
Average playtime forever                                                              0  
Average playtime two weeks                                                            0  
Median playtime forever                                                               0  
Median playtime two weeks                                                             0  
Developers                                                         Reality Expanded LLC  
Publishers                                                         Reality Expanded LLC  
Categories                      Single-player,VR Only,Steam Leaderboards,Family Sharing  
Genres                                                              Action,Early Access  
Tags                                                                                NaN  
Screenshots                 https://shared.akamai.steamstatic.com/store_item_assets/...  
Movies                                                                              NaN
```


`In [3]`

```python
n_rows = 0
for chunk in pd.read_csv(LOCAL_PATH, usecols=[0], chunksize=200_000, index_col=False, skiprows=1, header=None):
    n_rows += len(chunk)
print(f'{n_rows:,} rows (page claims about 124k)')
```

**Output:**

```
125,855 rows (page claims about 124k)
```


## 3. Load (URL and e-mail columns are skipped on purpose)


`In [4]`

```python
SKIP = re.compile(r'(url|website|email|link|image|screenshot|movie|video|header)', re.I)
all_cols = list(FIXED)
keep = [c for c in all_cols if not SKIP.search(str(c))]
print('skipped:', [c for c in all_cols if c not in keep])

df = pd.read_csv(LOCAL_PATH, skiprows=1, names=FIXED, usecols=keep, nrows=LOAD_ROWS, index_col=False, low_memory=False)
print(df.shape)
print(f'{df.memory_usage(deep=True).sum() / 1e6:.0f} MB in memory')
df.head(3).T
```

**Output:**

```
skipped: ['Header image', 'Website', 'Support url', 'Support email', 'Metacritic url', 'Screenshots', 'Movies']
(125855, 33)
238 MB in memory
```

```
                                                     0                                                            1                                                            2
AppID                                          2539430                                                       496350                                                      1034400
Name                        Black Dragon Mage Playtest                        Supipara - Chapter 1 Spring Has Come!                            Mystery Solitaire The Black Raven
Release date                               Aug 1, 2023                                                 Jul 29, 2016                                                  May 6, 2019
Estimated owners                                 0 - 0                                                    0 - 20000                                                    0 - 20000
Peak CCU                                             0                                                            0                                                            0
Required age                                         0                                                            0                                                            0
Price                                              0.0                                                         5.24                                                         4.99
Discount                                             0                                                           65                                                            0
DLC count                                            0                                                            0                                                            0
About the game                                     NaN  Springtime, April: when the cherry trees come into full ...  Immerse yourself in the most beloved, mystical and entra...
Supported languages                                 []                                                  ['English']                   ['English', 'French', 'German', 'Russian']
Full audio languages                                []                                                           []                                                           []
Reviews                                            NaN                                                          NaN                                                          NaN
Windows                                           True                                                         True                                                         True
Mac                                              False                                                        False                                                         True
Linux                                            False                                                        False                                                        False
Metacritic score                                     0                                                            0                                                            0
User score                                           0                                                            0                                                            0
Positive                                             0                                                          252                                                           21
Negative                                             0                                                            3                                                            3
Score rank                                         NaN                                                          NaN                                                          NaN
Achievements                                         0                                                            0                                                            0
Recommendations                                      0                                                          231                                                            0
Notes                                              NaN                                                          NaN                                                          NaN
Average playtime forever                             0                                                            8                                                            0
Average playtime two weeks                           0                                                            0                                                            0
Median playtime forever                              0                                                            8                                                            0
Median playtime two weeks                            0                                                            0                                                            0
Developers                                         NaN                                                       minori                                                  Somer Games
Publishers                                         NaN                                                   MangaGamer                                                       8floor
Categories                                         NaN  Single-player,Steam Trading Cards,Steam Cloud,Family Sha...                                 Single-player,Family Sharing
Genres                                             NaN                                                    Adventure                                                       Casual
Tags                                               NaN                            Adventure,Visual Novel,Anime,Cute  Casual,Card Game,Solitaire,Puzzle,Hidden Object,2D,Color...
```


## 4. Column-role mapping
Each role lists several likely names. Check the printout and edit `COL` by hand if a role is wrong.


`In [5]`

```python
def norm(s):
    return re.sub(r'[^a-z0-9]', '', str(s).lower())

def find_col(*cands):
    lookup = {norm(c): c for c in df.columns}
    for cand in cands:
        if norm(cand) in lookup:
            return lookup[norm(cand)]
    return None

COL = {
    'id':        find_col('appid', 'app_id', 'id', 'steam_appid'),
    'name':      find_col('name', 'title'),
    'release':   find_col('release_date', 'releasedate', 'released'),
    'price':     find_col('price', 'initial_price', 'price_overview'),
    'dev':       find_col('developers', 'developer'),
    'pub':       find_col('publishers', 'publisher'),
    'genres':    find_col('genres'),
    'tags':      find_col('tags', 'steamspy_tags'),
    'cats':      find_col('categories'),
    'desc_s':    find_col('short_description', 'shortdescription'),
    'desc_l':    find_col('detailed_description', 'about_the_game', 'aboutthegame', 'about'),
    'pos':       find_col('positive', 'positive_ratings'),
    'neg':       find_col('negative', 'negative_ratings'),
    'recs':      find_col('recommendations'),
    'owners':    find_col('estimated_owners', 'owners'),
    'ccu':       find_col('peak_ccu', 'peakccu'),
    'playtime':  find_col('average_playtime_forever', 'average_playtime', 'avg_playtime_forever'),
    'meta':      find_col('metacritic_score'),
    'user_score':find_col('user_score'),
    'score_rank':find_col('score_rank'),
    'ach':       find_col('achievements'),
    'dlc':       find_col('dlc_count', 'dlccount'),
    'discount':  find_col('discount'),
    'age':       find_col('required_age', 'requiredage'),
    'langs':     find_col('supported_languages', 'languages'),
    'win':       find_col('windows'),
    'mac':       find_col('mac'),
    'linux':     find_col('linux'),
    'notes':     find_col('notes'),
    'reviews_txt': find_col('reviews'),
}
for k, v in COL.items():
    print(f'{k:12s} -> {v}')
unmapped = [c for c in df.columns if c not in COL.values()]
print('\nnot mapped:', unmapped)

# Sanity checks: a shifted header shows up as text in numeric roles or numbers in text roles
def share_numeric(c): return pd.to_numeric(df[c].dropna().astype(str).head(2000), errors='coerce').notna().mean()
checks = {'desc_l': 'text', 'name': 'text', 'pos': 'number', 'neg': 'number', 'price': 'number', 'dlc': 'number', 'win': 'bool', 'dev': 'text'}
for role, kind in checks.items():
    c = COL.get(role)
    if not c: continue
    sh = share_numeric(c)
    bad = (kind == 'text' and sh > 0.5) or (kind == 'number' and sh < 0.9)
    print(f'{role:8s} {c!r:28s} numeric share {sh:.2f}  {"<-- CHECK: looks wrong" if bad else "ok"}')
```

**Output:**

```
id           -> AppID
name         -> Name
release      -> Release date
price        -> Price
dev          -> Developers
pub          -> Publishers
genres       -> Genres
tags         -> Tags
cats         -> Categories
desc_s       -> None
desc_l       -> About the game
pos          -> Positive
neg          -> Negative
recs         -> Recommendations
owners       -> Estimated owners
ccu          -> Peak CCU
playtime     -> Average playtime forever
meta         -> Metacritic score
user_score   -> User score
score_rank   -> Score rank
ach          -> Achievements
dlc          -> DLC count
discount     -> Discount
age          -> Required age
langs        -> Supported languages
win          -> Windows
mac          -> Mac
linux        -> Linux
notes        -> Notes
reviews_txt  -> Reviews

not mapped: ['Full audio languages', 'Average playtime two weeks', 'Median playtime forever', 'Median playtime two weeks']
desc_l   'About the game'             numeric share 0.00  ok
name     'Name'                       numeric share 0.00  ok
pos      'Positive'                   numeric share 1.00  ok
neg      'Negative'                   numeric share 1.00  ok
price    'Price'                      numeric share 1.00  ok
dlc      'DLC count'                  numeric share 1.00  ok
win      'Windows'                    numeric share 0.00  ok
dev      'Developers'                 numeric share 0.00  ok
```


## 5. Profile: missing values, empty strings, zeros, duplicates


`In [6]`

```python
rows = []
for c in df.columns:
    s = df[c]
    empty = int((s.astype(str).str.strip().isin(['', '[]', '{}', 'nan', 'None'])).sum())
    zeros = int((pd.to_numeric(s, errors='coerce') == 0).sum()) if s.dtype != object else 0
    rows.append({'column': c, 'dtype': str(s.dtype), 'null_%': round(s.isna().mean()*100, 2),
                 'empty_or_blank_%': round(empty/len(df)*100, 2), 'zero_%': round(zeros/len(df)*100, 2),
                 'unique': int(s.nunique(dropna=True)),
                 'role': next((k for k, v in COL.items() if v == c), '')})
profile = pd.DataFrame(rows)
profile
```

**Output:**

```
                        column    dtype  null_%  empty_or_blank_%  zero_%  unique         role
0                        AppID    int64    0.00              0.00    0.00  125855           id
1                         Name      str    0.00              0.00    0.00  124644         name
2                 Release date      str    0.00              0.00    0.00    5141      release
3             Estimated owners      str    0.00              0.00    0.00      14       owners
4                     Peak CCU    int64    0.00              0.00   84.36    1110          ccu
5                 Required age    int64    0.00              0.00   98.98      15          age
6                        Price  float64    0.00              0.00   21.18     953        price
7                     Discount    int64    0.00              0.00   67.57      88     discount
8                    DLC count    int64    0.00              0.00   85.67     117          dlc
9               About the game      str    6.72              0.00    0.00  116776       desc_l
10         Supported languages      str    0.00              6.67    0.00   19614        langs
11        Full audio languages      str    0.00             59.29    0.00    3785             
12                     Reviews      str   90.32              0.00    0.00   11987  reviews_txt
13                     Windows     bool    0.00              0.00    0.03       2          win
14                         Mac     bool    0.00              0.00   82.74       2          mac
15                       Linux     bool    0.00              0.00   87.23       2        linux
16            Metacritic score    int64    0.00              0.00   96.62      73         meta
17                  User score    int64    0.00              0.00   99.97      31   user_score
18                    Positive    int64    0.00              0.00   36.16    5541          pos
19                    Negative    int64    0.00              0.00   46.43    2726          neg
20                  Score rank  float64   99.97              0.00    0.00       3   score_rank
21                Achievements    int64    0.00              0.00   48.57     449          ach
22             Recommendations    int64    0.00              0.00   83.30    5340         recs
23                       Notes      str   81.48              0.00    0.00   19332        notes
24    Average playtime forever    int64    0.00              0.00   79.20    3037     playtime
25  Average playtime two weeks    int64    0.00              0.00   96.86     995             
26     Median playtime forever    int64    0.00              0.00   79.20    2512             
27   Median playtime two weeks    int64    0.00              0.00   96.86     999             
28                  Developers      str    6.71              0.00    0.00   72859          dev
29                  Publishers      str    7.09              0.00    0.00   64607          pub
30                  Categories      str    7.12              0.00    0.00   14058         cats
31                      Genres      str    6.69              0.00    0.00    2922       genres
32                        Tags      str   33.77              0.00    0.00   77184         tags
```


`In [7]`

```python
if COL['id']:
    print('duplicate ids:', int(df[COL['id']].duplicated().sum()))
if COL['name']:
    print('duplicate names:', int(df[COL['name']].duplicated().sum()), '(different games can share a name)')
print('fully duplicated rows:', int(df.duplicated().sum()))
```

**Output:**

```
duplicate ids: 0
duplicate names: 1210 (different games can share a name)
fully duplicated rows: 0
```


## 6. Parsing and derived features
Derived columns start with `x_`. Raw columns are not changed.


`In [8]`

```python
def n_items(s):
    # counts list items in a string such as 'A,B,C', \"['A','B']\" or \"{'A': 1, 'B': 2}\"
    s = s.fillna('').astype(str).str.strip()
    out = np.where(s.str.startswith('{'), s.str.count(':'),
          np.where(s.isin(['', '[]', 'nan', 'None']), 0, s.str.count(',') + 1))
    return pd.Series(out, index=s.index)

def split_items(s):
    s = s.fillna('').astype(str)
    s = s.str.replace(r':\s*\d+', '', regex=True)   # dict-style tags: drop the vote counts
    s = s.str.replace(r'[\[\]\{\}\'\"]', '', regex=True)
    return s.str.split(r'\s*,\s*')

if COL['release']:
    df['x_release'] = pd.to_datetime(df[COL['release']], errors='coerce')
    df['x_year'] = df['x_release'].dt.year
if COL['price']:
    df['x_price'] = pd.to_numeric(df[COL['price']], errors='coerce')
if COL['pos'] and COL['neg']:
    df['x_pos'] = pd.to_numeric(df[COL['pos']], errors='coerce')
    df['x_neg'] = pd.to_numeric(df[COL['neg']], errors='coerce')
    df['x_n_rev'] = df['x_pos'] + df['x_neg']
    df['x_pos_ratio'] = df['x_pos'] / df['x_n_rev'].where(df['x_n_rev'] > 0)
for role in ['desc_s', 'desc_l']:
    if COL[role]:
        t = df[COL[role]].fillna('').astype(str)
        df[f'x_{role}_chars'] = t.str.len()
        df[f'x_{role}_words'] = t.str.split().str.len()
for role in ['genres', 'tags', 'cats', 'langs']:
    if COL[role]:
        df[f'x_n_{role}'] = n_items(df[COL[role]])
if COL['owners']:
    lo = df[COL['owners']].astype(str).str.extract(r'(\d[\d,]*)')[0].str.replace(',', '').astype(float)
    df['x_owners_low'] = lo
if COL['win'] or COL['mac'] or COL['linux']:
    plats = [COL[k] for k in ['win', 'mac', 'linux'] if COL[k]]
    df['x_n_platforms'] = df[plats].astype(str).apply(lambda c: c.str.lower().isin(['true', '1', 'yes'])).sum(axis=1)

print([c for c in df.columns if c.startswith('x_')])
```

**Output:**

```
['x_release', 'x_year', 'x_price', 'x_pos', 'x_neg', 'x_n_rev', 'x_pos_ratio', 'x_desc_l_chars', 'x_desc_l_words', 'x_n_genres', 'x_n_tags', 'x_n_cats', 'x_n_langs', 'x_owners_low', 'x_n_platforms']
```


## 7. Which rows are real games?
The page notes many placeholder rows (zero values, empty descriptions). Playtests, demos and soundtracks may also be present.


`In [9]`

```python
n = len(df)
name = df[COL['name']].fillna('').astype(str) if COL['name'] else pd.Series('', index=df.index)
flags = pd.DataFrame(index=df.index)
flags['no_name'] = name.str.strip() == ''
flags['name_has_playtest'] = name.str.contains(r'playtest', case=False)
flags['name_has_demo'] = name.str.contains(r'\bdemo\b', case=False)
flags['name_has_soundtrack_or_ost'] = name.str.contains(r'soundtrack|\bOST\b', case=False)
flags['name_has_dlc_like'] = name.str.contains(r'\bDLC\b|expansion pack|season pass', case=False)
if 'x_release' in df: flags['no_release_date'] = df['x_release'].isna()
if 'x_desc_l_chars' in df: flags['no_long_description'] = df['x_desc_l_chars'] == 0
if 'x_desc_s_chars' in df: flags['no_short_description'] = df['x_desc_s_chars'] == 0
if 'x_n_rev' in df: flags['zero_reviews'] = df['x_n_rev'].fillna(0) == 0
if 'x_n_tags' in df: flags['no_tags'] = df['x_n_tags'] == 0
if 'x_n_genres' in df: flags['no_genres'] = df['x_n_genres'] == 0
summary = pd.DataFrame({'rows': flags.sum(), '%': (flags.mean()*100).round(2)})
display(summary)
```

**Output:**

```
                             rows      %
no_name                         1   0.00
name_has_playtest            8139   6.47
name_has_demo                  85   0.07
name_has_soundtrack_or_ost      4   0.00
name_has_dlc_like               4   0.00
no_release_date                 0   0.00
no_long_description          8462   6.72
zero_reviews                42899  34.09
no_tags                     42502  33.77
no_genres                    8423   6.69
```


`In [10]`

```python
# A working definition of 'usable game row'. Edit the rules, then check the count.
mask = ~flags['no_name'] & ~flags['name_has_playtest'] & ~flags['name_has_soundtrack_or_ost']
if 'no_release_date' in flags: mask &= ~flags['no_release_date']
if 'no_long_description' in flags and 'no_short_description' in flags:
    mask &= ~(flags['no_long_description'] & flags['no_short_description'])
df['x_is_game_row'] = mask
print(f'rows kept as game-like: {mask.sum():,} of {n:,} ({mask.mean()*100:.1f}%)')
print('This is a rough filter on names and empty fields. The file has no reliable type column, so demos, DLC and software may remain.')
```

**Output:**

```
rows kept as game-like: 117,711 of 125,855 (93.5%)
This is a rough filter on names and empty fields. The file has no reliable type column, so demos, DLC and software may remain.
```


## 8. Label feasibility
The project label is based on the share of positive reviews. Table: how many rows have at least N reviews, and how balanced the classes are for each cut.


`In [11]`

```python
if 'x_pos_ratio' in df:
    g = df[df['x_is_game_row']]
    floors = [1, 10, 25, 50, 100, 500, 1000]
    cuts = [0.70, 0.75, 0.80, 0.85, 0.90]
    out = []
    for fl in floors:
        sub = g[g['x_n_rev'] >= fl]
        row = {'min_reviews': fl, 'games': len(sub), '% of game rows': round(len(sub)/len(g)*100, 1)}
        for c in cuts:
            row[f'pos>={c:.2f}'] = round((sub['x_pos_ratio'] >= c).mean()*100, 1) if len(sub) else np.nan
        out.append(row)
    label_table = pd.DataFrame(out)
    display(label_table)
    print('Cells show the % of games labelled positive. A 50/50 split is the most balanced.')
else:
    print('positive/negative columns not found: label cannot be built from this file')
```

**Output:**

```
   min_reviews  games  % of game rows  pos>=0.70  pos>=0.75  pos>=0.80  pos>=0.85  pos>=0.90
0            1  82953            70.5       68.5       62.5       54.2       44.3       34.3
1           10  56661            48.1       71.4       63.3       53.5       41.2       28.8
2           25  40851            34.7       72.9       64.4       53.7       41.0       26.7
3           50  30623            26.0       75.2       66.4       55.1       42.0       26.8
4          100  22803            19.4       77.8       69.3       57.6       43.9       27.9
5          500  10507             8.9       84.4       76.7       65.3       51.4       32.9
6         1000   7209             6.1       86.5       79.5       68.8       55.1       36.3
```

```
Cells show the % of games labelled positive. A 50/50 split is the most balanced.
```


`In [12]`

```python
if 'x_pos_ratio' in df:
    sub = g[g['x_n_rev'] >= 50]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hist(sub['x_pos_ratio'], bins=40); ax[0].set_title('Positive ratio (>=50 reviews)'); ax[0].set_xlabel('positive / (positive + negative)')
    ax[1].hist(np.log10(g['x_n_rev'].clip(lower=1)), bins=40); ax[1].set_title('Review count (log10), all game rows')
    plt.tight_layout(); plt.show()
    print(sub['x_pos_ratio'].describe())
```

**Output:**

![cell 21 output](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABKUAAAGGCAYAAACqvTJ0AAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlcelbwAAAAlwSFlzAAAPYQAAD2EBqD+naQAAW71JREFUeJzt3Qm8TPUf//HPtWTfsy8he2QNRVIUJSUlQqVVmxZKtOhXKu27SotICyGEopREEcmeNVlC9n1fzv/x/v7/M/+Ze+de9zL3zF1ez8djuOfMd2bOfM/MnO/5nO/3843zPM8zAAAAAAAAwEdZ/HwxAAAAAAAAQAhKAQAAAAAAwHcEpQAAAAAAAOA7glIAAAAAAADwHUEpAAAAAAAA+I6gFAAAAAAAAHxHUAoAAAAAAAC+IygFAAAAAAAA3xGUAgAAAAAAgO8ISgEx1rVrVytfvnyqlU8vUut9de/e3Zo1axb154VZXFycPfHEE2mqKnbv3m2FCxe2zz77LNabAgAws9atW1uDBg2oi1R07bXXultGqvfLL7/ctQ39EKmu0nv9AekJQSkgnmzZsrmT7cAtX7581qhRIxsyZIhvdXXddddZpUqVMty+8ft9LVq0yD7++GN79tlnLZbeeeedsM9U6G3x4sUJyq9bt846derkgiu5c+e2Cy64wH744YeYbHt6U6BAAevVq5f17dvXDhw4EOvNAYA0oUSJEmHHHh1b6tSpY2+88YadOHEi1puH/6d58+bWuHHjFNXHL7/8YmPHjrWnn346JvV46NAh+/rrr127JW/evO7zNX/+/ETLr1ixwtq1a2cFCxZ05fWeZ86cmaBc//797YsvvrDff/89ld8BgFgjKAVEcPXVV5vnee62ZMkSq1q1qt1yyy2u8RZt6tGxZs2aVCufXqTG+3rxxRftnHPOSTM9pf7555/g5ypwq1mzZliZHTt22IUXXmgbNmywuXPn2n///ecabLpiOGXKFEtLtP2xDvhFcuedd7p6GzZsWKw3BQDSjCZNmgSPPToeXXrppfbQQw/Z448/nqqvO2nSJPvjjz9S9TUys+eff961E+K3J/yii39qwynQ1KNHjyTLrl+/3po2bWpHjx51F+W0XKNGDbvkkksSfEbUS6lhw4b2wgsvpPI7ABBrBKWAkyhXrpx99NFHduaZZ9rrr79OfaUT27dvt1GjRtmNN96Y4L53333XXdGbMGGCaxilJa+88or9+++/roFXoUIFy58/v2tw1q1b15084OSKFi1qrVq1svfff5/qAoAIihcvbi+99JK76DZw4EB6S6VTCi5+//33Eds6frn33nuDPaXy5MmTZFn1ftq3b5+7aFSmTBkrVKiQvf3221a6dGl75JFHEpTX8L3x48e7C3UAMi6CUkAynHHGGS5AoGBBwOjRo10Xa3WB1xC/iy++2H766aewxy1YsMCuuuoq121eXZQVWNBQrtBASPxcSroypOf++++/w7raHzt2LGJ5BSq0fVu2bEmw3f369bOsWbOGbbe6SLdp08Y1BHLmzGm1a9dOVv6dK6+80l2F27hxo7Vv394Nk2rZsqW77+GHHw5uZ5YsWdxzayx+aHfslL6vlNRzJGqkHT582F19i0+N8IULF1rbtm2tVKlSrkEVqet4LOj91qtXz84666yw9ddcc427qrhs2bJT3k8aovHWW2+5fZ4rVy7XdV69ApcuXeru175Qfeg54tOVdQ29bNGiRZI5pU72GqKea/F7r2lf6PkGDx4cXLd582a3LjQYrCuy+h7ps6CTKvUg+/XXXxNsr/a7hg/oKiwAICH9vp599tm2d+9el48vlHrm6tihY4h+y8877zwbN25c8H4FQXRfpGHS99xzjztmB54zsdw8J3sNXZDJnj172LYpgKbtvv7668OeS8cFXYw4mR9//NGVUztFF30uuuiiBL2Qhw4d6o7D2iZtm8rHH0KmgEqkfEfdunVzbb5QasOoJ9PatWvtiiuucIEbldEw89Chk2oDTZs2zb1WoI2kY2hSdHFNx+dIbZ3EJOf96TkVtFTbV+WUxuK3336z22+/3V2kPVUKXqnOlZ4gQO1UtZX13rdu3RpWXu/r+PHj9u23357S62l/hLZPte16LbUBoyUldZXc7Ql8ZlauXOm+I/rMVK5c2Q3TFLUFL7vsMre+bNmy9sEHH0TctpN9xxITeH212dXOUptLQUfZtWuXPfDAA+6ivc4/9PrqIaf1Aer9pjZoqPPPP9+972+++Sa4TqNRtC60Z/ubb75ptWrVcudNapOqB968efNOus1I5zwAYbJmzepdffXVYesOHz7snXnmmV65cuXc8qBBgzx9fR555BFv48aN3po1a7xu3bq5x37zzTeuzN69e72iRYt61113nffPP/94Bw8e9BYuXOg98MAD3o8//hh87i5dunhnnXVW2Otde+213tlnnx1xz8Qvv3jxYrctr7zySli548ePu+29/PLLg+vGjx/vZcuWzbv11lu9v//+29u1a5f34YcfemeccYb39ttvJ/lJaNOmjVe5cmX3/88//+xt377d+/TTTxOUO3r0qLdixQq3nfnz53d1cyrvK7n1nJh77rnHvS9tT2L+/PNP7+GHH/bKlCnjXqdixYrek08+6S1fvjxi+ZdfftmVS85t3rx5wcepbrVOnwfVvz5L11xzjXv9UAcOHPDi4uJcXcT39ddfu+f46quvTnk/de3a1cuXL583ePBgt37t2rVex44dvYIFC3qrV692Zfr06ePqd8OGDWHPO3XqVPf6n3/+eXCdlh9//PGwcsl5jWeeecbVw549e9yy9pEekytXLlc24LPPPnOvsWjRIrc8atQoVz/6zOqzu2PHDu/777/32rVrl6Aepk+f7h6r5wCAzK548eJekyZNwtadOHHCHS/0+6u/A3TM0G/tQw895H7D9Vv72muvuWPDF1984cro+KLf2CFDhoQ9p9o6+r2/8cYbg+tatWrl1a9fP6xccl5j9uzZ7jV0/AvQ772OFYULF3btHNmyZYt7Lh2jk6Ljksp1797dHed1DPrll1+8tm3bBss899xzrkz//v3d86qtpOO12hMqG1C6dOmIx+qbb77Z1XWoRo0aeQ0aNHDPo/e0e/du74MPPnDv7b333gsre9FFF7nyyXX99de7tkUkkeo9ue9Px3Ydp9966y13LF+2bJl31VVXeS1btvSKFCmS6PboeeO3gQL+/fdfd5/awfEF6uOnn34KW6/PpT6falucriNHjnhLlixx70P7aOvWrUnWVaR1kZxqXSW1PfoM6LX1eVdd7ty507VXs2fP7to3rVu39ubOnevWq92muvvjjz9S/B1LTOD19TqzZs1ynxU95tChQ17dunW9kiVLepMnT3af5SlTprjvw7nnnuvasXL//fd7BQoUCLbB1WbT6+q7e++99wZf54033nDbrja+vP/+++49Dh8+3H0/t23b5s5dOnfufNL9gPSNoBRwkqDUunXrXCMjEPjRD7IaQ5dccknY49Q4ql69ulepUiW3rB9xPUY/2kk53aCUNG7c2L12qEmTJrnX14m8HDt2zAVfmjZtGtb4lAcffNA1ItWYTIyCHHq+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qKdU7ty5rVq1askqmydPHqtQoYIvZQAAAAAAAJDJc0oBAAAAAAAAJ0NQCgAAAAAAAL5L0fA9AED6RI4owH/r16+3BQsWWN26da106dJh961atcqWLVsWti579uwRJ3RZsWKFrV271ipXrmzly5eP+FrRKgMAAOAnglIAAABRpEBUv379bP78+W6CmGHDhlnXrl3DygwfPtxeffVVa9KkSXBd3rx5w4JSx44dsy5duth3331ntWrVcs+n2Ynfeecdi4uLi2oZAACAWCAoBQAAEEUbN260W265xdq2bWvZsiXe1KpatapNmDAh0fvffPNN+/HHH23hwoWuZ5OCSY0bN3aBrM6dO0e1DAAAQCyQUwoAACCKLr/8cmvXrp1lzZo1yXKHDh2yadOm2e+//2579+5NcP+nn35q119/fXCoXZ06dVxPKq2PdhkAAIBYICgFAAAQA8uXL7fHHnvMbr31VitVqpQNHDgweJ+G3C1ZssRq164d9hgFlDQ8MJplIjl8+LDt2bMn7AYAABBtDN8DAADw2YUXXujyTRUtWtQtDxkyxAWnatasaRdddJHt27fPjh8/boULFw57XJEiRWzXrl3u72iViWTAgAH29NNPR+39AgAAREJPKQAAAJ8p8BQISIkSj59zzjk2ZswYt3zGGWe4/w8cOBD2OC0H7otWmUj69u1ru3fvDt40kyAAAEC00VMKAAAgDShUqJD9999/7u/cuXNbsWLF7N9//w0ro+BQhQoVolomkhw5crgbAABAaqKnFAAAgM+2b9+eYMa+P//80+rVqxdc17p1axs7dqx5nueWjxw5YuPHj3fro10GAAAgFugpBQAAEEXbtm2zWbNmBZfnz59vBQsWtHLlytm5557r1l1xxRVuCF/dunVd+TfeeMMqVapkd911V/Bx/fr1swYNGtgNN9xgbdq0sS+++MJOnDhhvXr1inoZAACAWKCnFAAAQBRt2LDB3n//fXdTEGjZsmXu72nTpgXLTJ061cqWLWsTJ060RYsWuRxOc+bMsfz58wfLnH322TZ37lwrWbKk6+mkGfRUJjQXVbTKAAAAxEKcF+jLnQFp+uICBQq4BJ2hjTwAyGzK95kY600AombNC21SrTZpO8SuXlL6O5WanwMAAOBP24GeUgAAAAAAAPAdQSkAAAAAAAD4jqAUAAAAAAAAfEdQCgAAAAAAAL4jKAUAAAAAAADfEZQCAAAAAACA7whKAQAAAAAAwHcEpQAAAAAAAOA7glIAAAAAAADwHUEpAAAAAAAA+I6gFAAAAAAAAHyXzf+XBACcrvJ9JlKJAAAAANI1ekoBAAAAAADAdwSlAAAAAAAA4DuG7wFAGsBwPAAAAACZDT2lAAAAAAAA4DuCUgAAAAAAAPAdQSkAAAAAAAD4jqAUAAAAAAAAfEdQCgAAAAAAAL4jKAUAAAAAAADfEZQCAAAAAACA7whKAQAAAAAAwHcEpQAAAAAAAOC7bP6/JABkfOX7TIz1JgAAAABAmkZPKQAAgCg6evSojRw50i655BIrWLCgffXVVxHLjRs3zho2bGjFixe3pk2b2s8//xzTMgAAAH4jKAUAABBF77zzjo0YMcIee+wx2717tx05ciRBmWnTptl1111nXbt2tVmzZrkAVuvWrW3x4sUxKQMAABALcZ7neZZB7dmzxwoUKOAahPnz54/15gDIRBi+B6SeNS+0SdNtBzWt4uLi3N/6f9iwYS4gFOqKK66wLFmy2IQJE4Lr6tat626DBw/2vYwf9RLt383U/BwAAIDTk9y2Az2lAAAAoigQkErKjBkzrEWLFmHrLr30Urc+FmUAAABigUTnAAAAPl853Lt3r8vvFKpYsWK2ceNG38tEcvjwYXcL3WYAAIBoo6cUAABADGhIXahs2bK5oX+xKhNqwIABrst94Fa2bNlkvisAAIDkIygFAADgo3z58lmuXLls27ZtYeu3bNniejD5XSaSvn37uhwQgdv69etP810DAAAkRFAKAADA55xT5513nk2fPj1svWbJa9Soke9lIsmRI4dLShp6AwAAiDaCUgAAAD574IEHbOzYsfbNN9/YsWPH7JNPPrHff//devToEZMyAAAAsUCicwAAgChSL6Srr746uNy9e3e777777KabbrK33nrLrWvfvr298sordtttt9nOnTutRIkSNnToUGvSpEnwcX6WAQAAiIU4L6ksl6fg+PHjdvTo0fAXiYtz3cAjOXHiRILkm6dSJhLNFKPknMqFQLdzAH4q32ciFQ6kkjUvtEm1uo1G20G9kfbt25dgvdpCyu8U38GDByOuj1WZWLWpUvq7mZqfAwAAcHqS23aI+vA9zdaSO3duK1iwYPB21llnJSj34YcfWrly5Sx79uxWqVIlGzVq1CmVAQAASEs0s11oOyhwSywYlJwgkZ9lAAAA0vXwvYYNG9qsWbMSvX/8+PF277332meffWZXXnmlDRkyxDp16mS//vprMOlmcsoAgF/o+QQAAAAA6STReVKjAl9//XW76qqr7Prrr3e9qu655x5r0KBBMM9CcssAAAAAAAAgfUqVoNS8efNc93CNG2zRooXNnTs3LFilGV8uuuiisMdcfPHFNnPmzGSXAQAAAAAAQPoV9aBUmTJlbPjw4bZjxw5bvny5lS1b1po3b27//POPu3/v3r124MABK1q0aNjjihUrZps3b052mUgOHz7skmmF3gAAAAAAAJAJglLdunWza665xg25K1mypH300Ucu4/rHH3+cYEa9+MuapS+lZeInWddrBW4KiAEAAAAAACCTJDoPe4Fs2axKlSr2999/u+V8+fJZnjx5bMuWLWHltFyiRIlkl4mkb9++1rNnz+CyekoRmAIQCYnLAQAAACCDJjoPHVK3dOlSN6xP1NOpSZMmNnXq1LByP/74o1uf3DKR5MiRw+WxCr0BAAAAAAAgEwSlNGPe999/b1u3bnXBqC5dutj+/fute/fuwTKPPPKITZw40T744APbtGmTG3a3cOHCsF5OySkDAAAAAACA9CnqQal+/frZwIEDrVatWtamTRs3fG/OnDlWqVKlYJmWLVva559/bm+//bZVq1bNRo8ebePHj7fatWunqAwAAAAAAADSp6jnlGrQoIGNGzfupOU6duzobqdbBgAAAAAAAOlPqueUAgAAAAAAAOIjKAUAAAAAAADfEZQCAAAAAACA7whKAQAAAAAAIP0nOgcAAAAym/J9Jqao/JoX2qTatgAAkF7QUwoAAAAAAAC+IygFAAAAAAAA3zF8D0CmHDYBAEBGxnBCAEB6QE8pAAAAAAAA+I6eUgAAAIDP6MkEAABBKQAAACDNY5g6ACAjoqcUAAAAkMnRcwsAEAsEpQCkSVwRBgAAAICMjUTnAAAAAAAA8B09pQAAAHw2efJkGz9+fNi63Llz20svvRS2bufOnTZs2DBbu3atVa5c2W666SZXLjXKAAAA+I2eUgAAAD6bM2eOTZw40apVqxa8KVgUavPmzVavXj0bOXKkFSxY0D744ANr3Lix7du3L+plAAAAYoGeUgB8QY4oAAhXvHhxu++++xKtlmeffdZy5sxpU6ZMsRw5ctj999/vAldvvfWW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fTf0HXn//feD6xRo0sH3qaeeSrSi1Jsqfo9P/a699tprVG4qSW5Q6oILLvC6du0atq5du3auwYm0Tb3idJU6VJ8+fdwJJTyCUklo2rRpsi7CZSadO3f2WrZs6WX2k+lGjRq5ixXqhUlPqf8blFJwSoHdffv2eZmdetHpYsjff/8d601Js8aMGeM+N4GLfX4g0TmSNG/ePKtfv37YuoYNG7r1yaWx7jt27LBKlSpR21GkfVCvXr2wcb7aN8pDoRxTiXnmmWcsb968du+997I/UnHfKEdR1apVg+s0Xj137tyJfnemTZvmch9ceeWVtm7dOpcDQLkAEF1Lly5135HQ3zXl+tJyUr9rzz//vL366qv22Wef2Q8//GB33nmny/Vy0003sYsywHEKaWvfbdiwweUOAhLLpanfctqVZr///rv99NNP9tJLL9n3339vffv2zdQfmscff9zl17rttttivSlpSvv27e2GG25w+WcffPBB197MrH788UerUaOGy033119/ud+So0ePxnqz0pSPP/7YGjVqZLVq1fLtNUl0jkSpJ50SKBYpUiRsvZaVwFwJsnPkyJFkDepL3q1bNzv33HOtbdu21HYUKdCnJPLx903gvsQCHx9++CEna6lM9R//exPYP4ntGyVbVCDriSeesG+//dYlOFeyczUwn3zyydTe5EwjUP+Rftf++eefRB+nYOHYsWPt0UcfdUm0lRBSgapI+xn+UYDx4MGDEfenktjrOOZLgk5E7bcy9DhGwnpEootq2bJlcxcHMrv+/fvbpk2bbPny5dahQwdr0KCBZVYKyn3++ee2YMGCWG9KmqEg1JQpU6xFixZuefbs2e5v/c5m1ral2tuaKEEJvNVOUBtCN50fca5qrn6+++47GzRokK/7hZ5SSJQa8jroq9EfSl9cyZ49+0lnqurcubPL6K+TuZOVR8qoPhPbN5FmkNDJWZcuXVyQULMczZgxwwU9tF5/q1GD1Ns3gf2T2Oweeoyu/mp/6DuzaNEiGzNmjD311FM2efJkdk0U941E+u4ktm8UgL/44otdEDjQi2369On2yCOP2EcffcS+SaP7U8cvAlIZ6zgG6EKNjo3ffPONnXnmmZm+QiZMmOBmUtaxSbP9qp2XGekiuHou33777a7ni9q1utCkcxH9rRnWMiO1WwIBqUBPVPUiGz58uGXm486sWbPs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/PPP9t9//1lcXJwrU7duXStQoEDw8X7WY9myZa1p06b2wQcf2LPPPpusugIAAACQvhCUAqKsR48eVqlSJVu6dKnVrl3bncBrWb1L8uTJEzxBb9eunQsIFC5c2J2c68RbAYvACfvVV19t8+fPd8EYBV0UxBg7dqwLRmi41O233+5O5BVYUKBAwZkDBw64x19//fVhZbQNzz//vK1fv96yZPm/HSRPnDhhHTp0sD59+rhAgbb3qquuckGP8uXLuyF5rVq1siFDhgQfk1jQpFmzZi5oEsmECROsefPmYc+R2erodKiuKleubKtXr7YaNWq491uiRAmbMWOG5ciRw5VJznapbq+99loXgFIdb9++3fbt22fdu3cPBqVU54sWLXJBJdWner8p+HTppZe6+/2ux0suucTlIiMoBQAAAGRQHoCoOuuss7wSJUp4mzZtcsvbtm1z65555hm3fOTIEa9y5creXXfdFXzMqFGjvKxZs3pLlixxyz///LOXK1cub9euXcEykyZN8vbv3+/+Puecc7zXX389eF/VqlW9t99+O2w7Qsts3brVy5YtmzdlypTg/T/88INbt3nzZu/48eNe9erVvf79+wfv37lzp1e+fHnvww8/TPL9XnbZZd4bb7yR6P163ueffz5T11Eobcf48eOTXV71UqtWLW/v3r3B1yxUqJD36aefuuXkbJfqU8u9evUKltF9OgQMGDAg0dd+88033ePib79f9Thu3DgvLi7OO3z4cLLrCwAAAED6QU4pIBV07drV9WaRIkWK2G233WZfffWVW1ZPEvVAeeyxx4Ll1YNFvWFGjRrlltWDRD2B/vrrr2AZ9STRcLdTceaZZ7rHf/7558F1+ls9YIoVK+Z6Ian3SpkyZdw2qHfK999/73ovTZ06NdHn1fC6adOm2ZVXXplomW3btlmhQoUybR1pOJt6GwVu6mmkHkeh6042K6HqKm/evO7vggULut5ly5cvd8vJ2a4//vjDDbN85JFHwvKAqQdafBs2bHCPHzFihBvGp8dp2F8s6lGfG/XaUq8uAAAAABkPw/eAVKAhSaEqVKjghkOJ/s+WLZvLmRNKOZECZRo2bGhPPPGEtWnTxgUONIzpjjvucMPUTlWXLl3srrvusnfffdctf/311/bee++5vxV40LCpSZMmhT1GwSINGUuMggl6b9r2xCiYouBVZq2jOXPm2G+//RZcVlBKgarA+xDl40pqZsL4wSMN2zt06FCyt0tD6XLmzOnyRAXoMeXKlQt7jIbXvf32264OixYt6pLUy5YtW9yy3/UY+NwkNjQUAAAAQPpGUApIBTt37kywrB4kov/Vw0fBidCTbSV8Dk3U3a9fP9dTSMmt1YPo/PPPd8GMUw26KP/SnXfe6XI8qfeJ8vwoZ5Pkz5/fLb/55pthgYuT0XMl1UtKlGfon3/+ybR1dP/997tbgJJ6a2a5k9VbciVnuxTUUhBLNwWnIu2DFStW2IsvvujyRZ177rlu3eLFi23cuHGuLmJRj/rcKE9YoJcYAAAAgIyF4XtAKoh/Iq+eIoFZxzTrmU6ytS5AvWbUo0azjcnmzZtdUEa9hRRgefnll13Cb5WJRM8X6DmTGA1ru+aaa9xQKt30d2Com15Xya8HDRoU9hgFDzQbWyR6f99+++1JgyuamS0w81pmqyM/JGe7NIueemJ98803CWYtDFBZ9WDSEMmAwFDJWNWjPjctW7ZMZk0AAAAASG/oKQWkAg1R0uxibdu2tR9++MHmzp3rprYP9Fp5+umn7Z577nHltPzWW2+54WcqL+r5oxnNNGOZhrlp+NeuXbvcMK9IGjRoYMOGDXNDrDS0q2PHjonmJgq8hmbNC1CeIg2vUl4n9U5RcGjTpk02ZswYN6RLM6zFpzxFCk4EAkmJufnmm+3JJ5+0ZcuWuV5CmamO/JCc7dLQOPXO0vDGVatWuaCQ6lO9lpQ3SurXr+96JV133XUuf5fyeinfVazqUXm29Dj1tgIAAACQMdFTCkgFzz33nLVv396d2Cuh8+zZs8N6oPTs2dP1AlJvH5VRAurQE/fWrVu7k3T1JPr555+tZMmSrmeLkkHL5ZdfblWrVg2W17CrG264wSWKHjt2rHtc/DKBXksqp5v+DnXjjTe6bdFrKRG3eiEp+JBYsEXBAm2neiolRcmtNZRLw7UyWx1FohxY6tGVXArsxM/Z1bx5c9f7KSXb9dRTT7lgkBLIKwik4Y7aN4HhkQpUaeijhu6pPhV0mjFjhgs6KZDkdz0OHTrUvccLL7ww2XUFAAAAIH2J0xR8sd4IICNRrx0l4L799tstI1PPGgWOlNT6ZJS76KGHHnJBEQ0jyyx1lJYoH1downTN3qf8XBoi16hRI0trevXqZd26dbNatWrFelMAAAAApBKG7wFIMQ3bU88Y9ZBJjkKFCtmQIUOo6RiaOHGi63nWqlUr2717t5tlT7220mJASl599dVYbwIAAACAVEZQCoiySMOtMhrN4PbFF1+c8uMzQx2lNRoyp+Dg999/74bcaRhe586dY71ZAAAAADIxhu8BAAAAAADAdyQ6BwAAAAAAgO8ISgEAAAAAAMB3BKUAAAAAAADgO4JSAAAAAAAA8B1BKQAAAAAAAPiOoBQAAAAAAAB8R1AKAAAAAAAAviMoBQAAAAAAAN8RlAIAAAAAAID57f8AD+WSMW6A6PAAAAAASUVORK5CYII=)

```
<Figure size 1200x400 with 2 Axes>
```

```
count    30623.000000
mean         0.785306
std          0.154546
min          0.071429
25%          0.700488
50%          0.820456
75%          0.904762
max          1.000000
Name: x_pos_ratio, dtype: float64
```


## 9. Leakage check
Columns that exist only after launch must not be model inputs. The table lists columns that look post-launch and, where possible, how well each one alone predicts the label (AUC 0.5 = no signal).


`In [13]`

```python
POST_ROLES = ['pos', 'neg', 'recs', 'owners', 'ccu', 'playtime', 'meta', 'user_score', 'score_rank', 'reviews_txt']
post = {k: COL[k] for k in POST_ROLES if COL[k]}
print('post-launch columns found:', post)
print('also check: price/DLC/languages/platforms may have changed since launch, because the page shows the store state at scrape time.')

if 'x_pos_ratio' in df:
    try:
        from sklearn.metrics import roc_auc_score
        sub = g[g['x_n_rev'] >= 50].copy()
        y = (sub['x_pos_ratio'] >= 0.80).astype(int)
        res = []
        cand = {k: pd.to_numeric(sub[v], errors='coerce') for k, v in post.items() if k not in ('pos', 'neg', 'reviews_txt')}
        cand['x_owners_low'] = sub.get('x_owners_low')
        cand['x_n_rev'] = sub['x_n_rev']
        for k, s in cand.items():
            if s is None: continue
            m = s.notna()
            if m.sum() > 100 and y[m].nunique() == 2:
                res.append((k, int(m.sum()), round(roc_auc_score(y[m], s[m]), 3)))
        display(pd.DataFrame(res, columns=['column', 'rows', 'AUC vs (ratio >= 0.80)']))
    except Exception as e:
        print('AUC check skipped:', e)
```

**Output:**

```
post-launch columns found: {'pos': 'Positive', 'neg': 'Negative', 'recs': 'Recommendations', 'owners': 'Estimated owners', 'ccu': 'Peak CCU', 'playtime': 'Average playtime forever', 'meta': 'Metacritic score', 'user_score': 'User score', 'score_rank': 'Score rank', 'reviews_txt': 'Reviews'}
also check: price/DLC/languages/platforms may have changed since launch, because the page shows the store state at scrape time.
```

```
         column   rows  AUC vs (ratio >= 0.80)
0          recs  30623                   0.612
1           ccu  30623                   0.605
2      playtime  30623                   0.524
3          meta  30623                   0.521
4    user_score  30623                   0.500
5  x_owners_low  30623                   0.508
6       x_n_rev  30623                   0.591
```


## 10. Text fields


`In [14]`

```python
for role in ['desc_s', 'desc_l']:
    if COL[role]:
        s = df.loc[df['x_is_game_row'], f'x_{role}_words']
        print(f'--- {COL[role]} (words), game rows')
        print(s.describe(percentiles=[.1, .25, .5, .75, .9]).round(1).to_string())
        print('empty:', int((s == 0).sum()), f'({(s == 0).mean()*100:.1f}%)')
if COL['desc_l']:
    ex = df.loc[df['x_is_game_row'], COL['desc_l']].dropna().astype(str)
    print('\nSample long descriptions (first 250 chars):')
    for t in ex.sample(3, random_state=1): print('-', t[:250].replace('\n', ' '))
```

**Output:**

```
--- About the game (words), game rows
count    117711.0
mean        214.1
std         166.5
min           0.0
10%          72.0
25%         113.0
50%         177.0
75%         270.0
90%         392.0
max       11530.0
empty: 337 (0.3%)

Sample long descriptions (first 250 chars):
- Welcome To The Conway Estate! Nightdive Studios and Ziggurat Interactive have teamed up to bring back this sophisticated shooter laced with gallows humor and visual violence to bestow mayhem to all! Puzzle solving and strategic thinking are placed at
- This is a 'casual' game on the topic of environmental protection. We will experience its way home from the perspective of a young flying fish. On your way home, we will encounter various new and old obstacles. Sprinting and jumping are two basic abil
- ULTIRE: Balls Out is an action-packed game that is easy to pick up, but requires great precision and decision-making skills to master. Control your ball, collect pickups and avoid obstacles as you compete in different game modes: Elimination Arena A
```


`In [15]`

```python
# Language check: descriptions may not all be English
if COL['desc_l']:
    t = df.loc[df['x_is_game_row'], COL['desc_l']].dropna().astype(str).sample(min(5000, int(df['x_is_game_row'].sum())), random_state=0)
    ascii_share = t.apply(lambda s: np.mean([ord(ch) < 128 for ch in s[:300]]) if len(s) else 1)
    print(f'descriptions with < 80% ASCII in the first 300 chars (likely non-English): {(ascii_share < 0.8).mean()*100:.1f}% of a 5,000 sample')
    print('HTML tags present:', f"{t.str.contains('<[a-zA-Z]', regex=True).mean()*100:.1f}%", 'of the sample (strip before text models)')
```

**Output:**

```
descriptions with < 80% ASCII in the first 300 chars (likely non-English): 1.7% of a 5,000 sample
HTML tags present: 0.0% of the sample (strip before text models)
```


## 11. Distributions


`In [16]`

```python
gg = df[df['x_is_game_row']]
fig, ax = plt.subplots(2, 2, figsize=(12, 7))
if 'x_price' in gg:
    ax[0,0].hist(gg['x_price'].clip(upper=60), bins=40); ax[0,0].set_title('Price (clipped at 60)')
    print('free games:', f"{(gg['x_price'] == 0).mean()*100:.1f}%")
if 'x_n_tags' in gg:   ax[0,1].hist(gg['x_n_tags'].clip(upper=30), bins=30); ax[0,1].set_title('Tags per game')
if 'x_n_genres' in gg: ax[1,0].hist(gg['x_n_genres'].clip(upper=10), bins=10); ax[1,0].set_title('Genres per game')
if 'x_n_langs' in gg:  ax[1,1].hist(gg['x_n_langs'].clip(upper=40), bins=40); ax[1,1].set_title('Supported languages')
plt.tight_layout(); plt.show()
```

**Output:**

```
free games: 15.7%
```

![cell 28 output](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAABKUAAAKyCAYAAAAEvm1SAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlcelbwAAAAlwSFlzAAAPYQAAD2EBqD+naQAAlXhJREFUeJzs3Qd4FFX3+PETCCS0hBZ6kA5SRZpIV5oCAqIigqKCoiIg2IgNETQoFnz1tRcUOypIkSJSRUCUIiBFgUCk14SWUDL/59zff/bd3SSQQHZ2N/v9PM9Advbs7sxsdufmzL3nhlmWZQkAAAAAAADgoDxOvhgAAAAAAACgSEoBAAAAAADAcSSlAAAAAAAA4DiSUgAAAAAAAHAcSSkAAAAAAAA4jqQUAAAAAAAAHEdSCgAAAAAAAI4jKQUAAAAAAADHkZQCAAAAAACA40hKATBKliwp9913n+NH48yZM1KjRg2Jj4/PkW32135cjCuuuEI6d+4suUlqaqrExsbKhAkT/L0pAAAAAAIcSSkgF3jooYckLCzMteTPn18uu+wyuf/++2X//v0SyN544w05evSoDBkyxN+bEvQKFy4sDz74YLaTSOPGjZO6detKwYIFpVq1ajJq1Cg5ceJEutgFCxZIy5YtpVChQlK8eHG5+eabJSEhwSMmIiJCnnrqKXnuuefk0KFDl7xPAAAEm+PHj3u0y863cBEHQKgjKQXkIomJiWJZlhw+fFhefvll+eyzz6Rdu3Zy+vTpCz724MGD8s4774jTvaTGjx8vd911l0mo5AR/7Eew0oRUp06d5IsvvjDJQf29+eWXX0xSc8qUKR6xCxculI4dO0qzZs1k9+7dsnr1ahPfqlUrc8zd3XHHHXL27FneBwBASNI2jbbH3JfevXub+06dOuWxXi8sAkAoIykF5NLGkPZi0d5Hf/31l8yZM0cC0Q8//CB79+6V22+/3d+bEpLGjBljkktz5841ycvIyEgpU6aMPPnkk9KvXz+P2BEjRkitWrVMsjM6Otr0xNOk5759++TFF1/0iC1QoIDceOON8t5770laWprDewUAAAAgWJCUAnIxTSLYPahUeHi4PPLII6bXi/Z40SSEJhnOV4vp448/NrGa6NIYTTZoosvdRx99JI0bNzbDv4oUKWLqJK1ateqC2zd9+nSJiYkxQ8cykpXX9pbRftj7PW/ePGnYsKHZb61jpUkTb9mJzeq+nzx5UoYNGyalS5c2+3L99dfLzp07Jav0+Njd/HX7ypcvL3fffbdJ6CntqaT36ZC7//73v67Y9u3bn7eXmsZq8lITUeezfft2k7zq0aOHeV5b2bJl5aqrrpLJkyene8w111xj9nHt2rVZ3k8AAEKFli5wH8anw9+1vaFD6L17uOt5uGfPnqadUaJECVOe4cCBA+ZxY8eOdcXphaAXXnhBLr/8cjPUXms83nrrrbJp06bzbsvy5cvNc02dOtW0DSpVqmTaP3qOX7RoUbp47e319NNPm+3V7S5VqpTceeedrnaJ93NqG6p69eqmDaPrM5PV/czqsXPfhrffflsqV65s2mHanrFLDOj+VqlSxeyvtl10Gy5mfwFcPJJSQC62efNm8782SmwbN26U//znPzJp0iRzf+3atTN9vPa00gRPr169zOO2bNki/fv3N4+3DR8+XAYPHmxOzjt27DANH+1Fo8O6/vzzz/Nunw4V04TOxb52dmgySxskmkDRJJ0OMdPn12FrFxub1X2/5ZZbzPF+9913zdC3J554wjyfDp/LivXr17u6+R87dky++eYb+eOPP8yxOXfunEnE6X3aANXtsWM1sZYZTRZpo04TXLp/+hzaIGvQoIFMnDjRI9bel5o1a6Z7Hm346r4nJyd7rG/atKn5f/HixVnaRwAAQknRokU9hvFpz2Od9EXbGtpOsB05ckTatGkjW7duNRcVt23bJm3btpWHH3443XPq4zUppRcctabo77//LjfddJO8+uqrWdqmTz75RHbt2iUrVqwwbZqKFSuaoft626ZJnw4dOpgLh6+88opJGul26fa1bt3atFPcffrppybRo+0BTXBpWyUj2dnPrB47m7bB9ALeypUrzb6sW7fOtCnfeusts/26Ti++2W0+d9ndXwAXwQIQ9IYNG2bpxzkxMdHcPn78uPXtt99ahQsXtmrWrGmlpKSY9Xnz5rWKFi1q7vdWokQJa9CgQa7bv//+u3nOZ555JtPXXbNmjYkZM2aMx/pz585ZderUsbp3737e7c6XL5919913p1ufldfOaJszW6f7Xbx48XT73aNHD3M8Tp48me3YrO77okWLTNzbb7/tEbdw4UKzvlOnTtbFmDdvnnm8boetUKFC1uDBg7P0+ClTppjH6/727t3b2rFjh7Vv3z7r0UcfNetfeeUVV+yHH35o1k2fPj3d8zz22GPmvm3btnmsP3r0qFk/fPjwi9o/AAByEz3X6nnx1KlT54179tlnrSJFirhuazsjLCzMWr9+vUfcuHHj0rVD2rdvb7Vq1Srb27Zs2TLzXNdee63H+tTUVKt8+fLWNddc41r33//+18QuWLDAI3bXrl1WRESENX78eI/nbNeuXZa2ITv7mdVjZ29D165dPeLeeusts75Xr14e6999912zfvPmzdneXwAXj55SQC6iPaK0m7JeQdJePLfddpu5KqVdjW3XXnttplep3P3444/mf32OzMyYMcP8r0PA3OXJk8fUKMqoy7dNh5rpEDLton0xr51dGe23dt/W3kLew+2yEpvVff/555/N/zfccINHnF4N1PcpK9asWWOGLuowO+367j40759//pGLYdd60i7o2jNKr4bqzy+99JIZMjl69Oh0wwfch+55874vKirK/K/HDAAApKeTimhvIG0PaPtBz6XPPvus6X2jvX/smW912FmdOnU8HuvdrlDa23np0qWmNqT2BtJeRNnh/Zw68cl1110nS5YsMW02u/SC9q7W7XZXrlw503vau+2X0XZmJDv7mdVjZ9N9yKi8hfZ0cqfbr7SXli27+wsg+0hKAblw9j1tOGg9Hx0upnWM3OlwrazQbt8XirfH0msDQpMlefPmNQ0DXd58802TkMis0LUmffLly5du2FdWXzu7vI+D+zrv2eOyEpvVfbdrFmjCJyvb5E2HxrVs2VJSUlJMQXJtbOl7bNdksBuJ2aUNLHuYnQ7b806Y6ftiD//Uug5213pvdtKpePHiHuvt97VYsWIXtX0AAORmWudILzg1adLEXPDSIf16frdrfdrnd21HZNSGyGjdc889Z+pi6sWm+vXrm7qdffv2NWUQsiKz9o9ui31e1/aPtoW07ePe/tGkkF5Es9s9tqy25bKzn1k9du41MN3ZF0QzW+9+QS27+wsg+0hKASFGE0FZoQ0ZpbUFLpTY0MTJ2bNnTX0jTcToYo/z1xN3ZrR3TkZFIrPy2tnlfdXMfZ2ddMlObFb33Y63E20Xeh1v3333nelV9s4775gGps5spzIqxJkd9erVy/S9sa+s2r2fNFbZSSp32tDVOlp2zyjbnj17zP96HwAAkHS1lrSH+/jx402hbbt95n1+13ZERm2IjNbppCs6I662n/7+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3CgJCQkSHh4uFSpUkEDCexr8eA+DH+9h8OM9zB0icnleIczKLfMbAwAAAAAAIGgEdU0pAAAAAAAABCeSUgAAAAAAAHAcSSkAAAAAAAA4jqSUjyxevFi6desmDRo0kJtvvlnWrVvnq5cKaikpKfLpp59KmzZtzMw/J0+eTBejZc/eeustadWqlVx55ZUyYsQISUpKklD377//ymOPPSYtW7aU1q1byxNPPCGHDx9OFzdr1izp3Lmzmea7X79+snXrVgl1aWlp8tlnn8kNN9wgjRo1kl69esncuXPTxennVj+/+jnWz7N+rvE/+/btM8evbt26Gd533333ScOGDaVdu3bmeEPM8dLvOvfl/fff9zg0qampMnr0aGnatKk0a9ZMnn/+eTlz5gyHT0R27NghDzzwgDmOXbp0kYULF6Y7Lh9++KE5p+j5YsiQIXLo0CGOXRDRdoBOYNOkSRNp3ry5jB8/Xs6dO+fvzUI26CzY3t9zY8eO5RgGMJ3wIC4uzpzPH3744QxjdFKpe++915zXr7nmGvniiy8c305k7sCBA/LSSy+Zc1/Pnj3T3X/69Ol0n0tdvv32Ww5rgPj111+lf//+0rhxY7nuuuvko48+Mn+zuNPzoZ4X9fyo50k9X2b093PQ0ULnyFkrVqyw8ufPbz311FPWr7/+ag0cONCKjo62EhISONReOnXqZPXr18968sknteC+dezYsXTHaMyYMeb4ffnll9bPP/9sXXnllVarVq2stLS0kD6eVatWtcaPH2/98ssv1rx586ymTZtaV1xxhXXq1ClXzJw5c6zw8HDrxRdftJYuXWrdcsstVpkyZayDBw9aoeyFF16wBg0aZP3444/WH3/8YT3//PNW3rx5rWnTprlitm/fbn7v7rnnHvM5fuKJJ8znWj/fsMznr0OHDlaTJk3MsXOXmppq1a5d27r22mutRYsWWe+99545dh988EHIH7pChQpZb775prVx40bXcujQIY/j0rdvX6ty5crm93P69OlW+fLlzXkk1OmxKlGihDk++plcuHCh+R3cv3+/K+a1114zx/iTTz4x91999dVWo0aNrLNnz/p125F13bt3t2rWrGnOX99//71VqlQp66GHHuIQBhF9/7QN7P49t3fvXn9vFjKxefNmq0qVKtbYsWOtFi1aWL17904Xo21LfV/1O3fx4sXWO++8Y87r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+tkONvo3hL6v2p699tprze+o/q3hLj4+3ipWrJjH+9q/f38r2Bw4cMD1nt5www3W5ZdfbpUuXdpauHChR9yXX35pFSpUyGrVqpX5/Op32Pr1661gM2HCBKtixYrm70X7vR06dKhHjL6X+vvt/t6OGjXKCmYvv/yy+RtN31tvzzzzjGk36THR97VRo0amnesEklI+oF9WZcqUsXbv3m1u6wc1IiLC+uyzz3zxcnDzwQcfWMnJya7bc+fONY0h/YMdzvj666+thg0bWn369CEp5ZDExEST/I6Li3OtO3z4sLV48WKnNiFk6QlcT+zu3zs9evSwmjZt6tftyo0mTpxo/rD96aefMk1KacNSlzNnzpjb77//vpUvXz5r27ZtfthiZFdSUpL548690d+vXz+rRo0aufLCnialevXqZeVGX3zxhbV27Vpr5cqVmSaldN/1uzIlJcXcnjx5sknc/Pnnn1Yw+euvv8z+pqammj/iMktK5c2b1wp269atM9/BtnPnzlk9e/Y0CUj3dZrYcE/MPPnkk1bx4sU9zpXBQM8hx44dc93+8ccfze/z0qVLPZJS+r4Hux07dlgLFizwWNe3b1+TeLJpElWTFq+99pq5rd/L3bp1Mxfngs0333xjnThxwnVb28z63rq3nTUJNWDAACu3+P33300ibsSIEemSUnoxVfffvqCtn9VatWqZjgZOoKaUD3z22WfSp08f15ABHbrXqVMnsx6+NWDAAI/u4R06dDC316xZw6F3qMvvsGHD5PPPP5f8+fNzzB3y5ptvmi7Uo0ePdq3TbvKtWrXiPfAx7c5fokQJj++dypUrmyFkyFn9+/eXWrVqZXr/nj175Oeff5ahQ4eaYV/qzjvvNO/NN998w9sRBH788UdJTk4276FtxIgRsmXLFvntt98kN9JhazrcXYd9HT16VHILbQfrUKfzDYn64YcfZPDgwa7hQTfddJNUrFhRvvjiCwkml19+udnfrLR75s2bZ37PvYcEBQsd4tS+fXvX7Tx58pih1DqUT4fpKf2s/v333+aza9O2YVJSktn3YDJw4ECP4ZXXXXedaW95/12hZStmzpxp3t/9+/dLMNLPXtu2bT3WaQka/azadNiXGjRokPk/LCxMhg8fbobAbd68WYLJzTffLAULFnTdrlmzpvnffX/toYpTp041Q1G97wsmx44dk1tvvVXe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)

```
<Figure size 1200x700 with 4 Axes>
```


`In [17]`

```python
for role in ['genres', 'tags']:
    if COL[role]:
        ex = split_items(gg[COL[role]]).explode().str.strip()
        ex = ex[ex != '']
        print(f'--- top 20 {role} (of {ex.nunique():,} distinct)')
        print(ex.value_counts().head(20).to_string())
```

**Output:**

```
--- top 20 genres (of 33 distinct)
Genres
Indie                    82874
Casual                   51675
Action                   47335
Adventure                46286
Simulation               24911
Strategy                 23056
RPG                      21575
Free To Play             12603
Early Access             11571
Sports                    4971
Racing                    4169
Massively Multiplayer     2595
Utilities                 1091
Design & Illustration      584
Animation & Modeling       484
Education                  464
Violent                    413
Video Production           340
Game Development           323
Gore                       257
--- top 20 tags (of 452 distinct)
Tags
Singleplayer      50353
Indie             48554
Action            36811
Casual            36565
Adventure         35197
2D                26794
3D                17997
Simulation        17896
Strategy          17850
Puzzle            16370
Atmospheric       16284
RPG               15743
Colorful          14261
Pixel Graphics    13869
Story Rich        13345
Exploration       13241
Cute              12680
First-Person      12295
Fantasy           11501
Arcade            11495
```


## 12. Time coverage


`In [18]`

```python
if 'x_year' in gg:
    by = gg.groupby('x_year').agg(games=('x_year', 'size'))
    if 'x_n_rev' in gg:
        by['with_50_reviews'] = gg[gg['x_n_rev'] >= 50].groupby('x_year').size()
        by['pos_rate_>=0.80'] = gg[gg['x_n_rev'] >= 50].groupby('x_year')['x_pos_ratio'].apply(lambda s: round((s >= 0.8).mean()*100, 1))
    by = by.fillna(0)
    display(by.tail(20))
    by[['games'] + (['with_50_reviews'] if 'with_50_reviews' in by else [])].plot(kind='bar', figsize=(12, 4), title='Games per release year')
    plt.show()
    print('release range:', gg['x_release'].min(), 'to', gg['x_release'].max())
    print('future-dated releases:', int((gg['x_release'] > pd.Timestamp.today()).sum()), '(unreleased or coming-soon games have no real label)')
```

**Output:**

```
        games  with_50_reviews  pos_rate_>=0.80
x_year                                         
2007       90             87.0             63.2
2008      158            137.0             63.5
2009      321            259.0             56.8
2010      255            213.0             53.1
2011      260            240.0             46.7
2012      322            309.0             52.4
2013      468            433.0             48.3
2014     1523           1367.0             38.8
2015     2514           1901.0             39.1
2016     4140           2566.0             43.0
2017     5922           2688.0             45.3
2018     7460           2716.0             47.9
2019     7242           2426.0             56.7
2020     8743           2751.0             59.4
2021    10394           2571.0             61.2
2022    11383           2438.0             61.6
2023    13324           2697.0             63.5
2024    18076           3215.0             67.3
2025    21713           1517.0             70.6
2026     3306              0.0              0.0
```

![cell 31 output](data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAA+wAAAGeCAYAAAAOrItrAAAAOnRFWHRTb2Z0d2FyZQBNYXRwbG90bGliIHZlcnNpb24zLjExLjAsIGh0dHBzOi8vbWF0cGxvdGxpYi5vcmcvlcelbwAAAAlwSFlzAAAPYQAAD2EBqD+naQAAQyZJREFUeJzt3QmcXfP9P/5PIrtsRAi1pDSItfZYK6K2WIJaal+qtVR/KMpXa6mvCq2iqvIt/aLEvhNL7LEVJRSxk4igEksSiSyS+3+8P/3f+c7EZLLNnTkz83w+HjeZe+6593Puueeee17ns5xWpVKplAAAAIBCad3YCwAAAAB8m8AOAAAABSSwAwAAQAEJ7AAAAFBAAjsAAAAUkMAOAAAABSSwAwAAQAEJ7AAAAFBAAjsA0Cj+/Oc/p5tuusnaB4C5aFUqlUpzexAAiu7jjz9Ojz/+eBo7dmxq3bp1Wn755dOaa66Z1lprrcZeNOZh9dVXz5/TLbfcYl0BQC3UsAPQJE2aNCkdeuihaaWVVkp//etf0yeffJL+/e9/p2uuuSZtsMEGad11103//Oc/G3sxAQAWWpuFfyoANI6vv/46DRgwII0bNy49/fTTacMNN6zx+JgxY9IRRxyR3njjjW89BgDQVAjsADQ5f/jDH3Lt+X333VdrII9a93vvvTcH+rIXX3wx3XXXXfnvVq1apc6dO6d11lknbbPNNmmxxRarmm/48OHpH//4Rzr99NPTO++8k+65557Uvn37tPfee6cePXrkeWJ6vH70Ktt9993TiiuuWOtyxgmDRx99NH3xxRepd+/eaZdddkldunSpMU+81mOPPZY+//zzPM+2226bllxyyTrff/VlfPvtt9OwYcPy9B122CE3M1+YZan+mqNHj87ve+bMmen444+f5zLUNv+sWbPSww8/nF5++eV8f6ONNkpbb711mh/z89yrrroqlxvi8+vZs2eeZ873H5/RI488kl577bX8dzTBj888toEFLbO2PvgdO3ZMhx9++Lceu/POO9Mrr7yS/uu//it31ajv9xXfge9973tp0KBB+f09//zzuWVJbD8ANB+axAPQ5Fx55ZU5JEdAnZs2bdrk4F6bCE6vv/562nfffdOmm26aa+yrB9Hf/va36Y477kiHHXZY+uCDD3KT++gXHzX3N954Yzr44INzqPr73/+ep7/66qs1Xn/27NnpyCOPTGuvvXZ66KGHchi/8MILU58+fWo004/QFQEyyox5osxNNtkkPfjgg3W+//Iy3nrrrenAAw/MyxihPV7rT3/600ItS/k1b7/99rxe4kRA/D2vZaht/vfeey99//vfT4ccckg+IRH399prr7TjjjvWWNe1WZjnTp06NZ8wiPc/ePDgqukx/5ZbbpkOOuig9Oabb+ZxDs4///wclOM5i1JmiPUe6/ajjz6qMT1OXPzsZz/LJzTKYb0+31d524ntJT7/v/zlL+ndd99NI0aMqHPdAtAExaBzANBUfPHFFzFYamnXXXdd5NcaN25cqVu3bqWzzz67atovf/nLUqtWrUpHHnlkadasWXna1KlTS7169SrttNNOpYMOOqhq+tdff136zne+U9prr71qvG68XrzGAw88UDXtm2++Ke22226llVZaqTRjxox8a9++fen000+v8dwvv/yy9Nprr9W53OVlPPjgg/Prlp1wwgml1q1bl0aOHLlAy1L9NeP9zZw5M0+bMGHCPJdhzvnjtddcc83S6quvXvr888+r5h8zZkypa9eupZNOOqlq2mqrrVbac889ayzX/D63NkOGDCkttthipbfffjvfHzp0aN5W3nrrrRrzvfTSS/kzXdQy33vvvby+zzrrrBrTb7jhhlzubbfdVpH3FZZZZplSjx49Stdee23VtLo+LwCaJk3iAWhSJk6cmP/v2rXrtx679tprc+1lWTQjjtrf6s+NmuGo3Zw2bVpuIh2vEzWh1cX0qDkt145Gs+ftttsu16hHrXR5eocOHdL222+f7r///hrPvfjii3PtfzynLJo3n3zyyWnzzTfPTZij5jdqYqN2NmrBy6/ZrVu3fJuXKOfoo4+u0Zz/N7/5Ta5hjxYIsQzzuyzxHsqvedRRR+XWCaHcBaCuZZhz/uimEM3Phw4dmpZYYomqeaNFxP7775+XLWq5axOfzYI8N5r5R63yp59+mr755pv05Zdf5tYT8RlFc/FyLfqHH36YWxSUxYCEC1tmdd/97nfzuo0WGNH0vbweosZ76aWXTjvvvHNF3ldZ9+7d8/PL5vV5AdD0COwANCnlMBujxNflv//7v3NgKgf2CE3RDz1C0lZbbZX7iUdIjtuECRO+9fw5+wxHAAt9+/b91vQYob4cuiMcxutNnjw5L0P56qnxf3mZo/l4hOQTTzwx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G2644bdeFwAAoCWTkJqhqLGOwecGDBiQ70dovuuuu9Lll19eY76VV14538rmvA57hOg5Ve8XX7b55pvXuhxzvn5tJxbiBgAAwLcJ7M1Q1GQPGjQo9yePEd2fffbZdPDBB+fLrAEAANA0COzNUDRxj5D+0ksv5b7k0Zd9xRVXbOzFAgAAYAEI7M1UDDC3wQYbNPZiAAAAsJBc1g0AAAAKSGAHAACAAhLYAQAAoIAEdgAAAGgugf2bb75JM2fOrHOeUqmUJk+eXJh5AAAAoNkG9oceeigNGDAgde/ePXXt2jVtuOGG6fHHH//WfBdeeGFaaqml8uXFll122fT3v/+9Uedh7p555pn8udZlxIgR6bHHHmuxq/H6669Pb7/9dmMvBgAA0MIsUGCPMPzrX/86X9t74sSJaZtttkkDBw5M77//ftU8t9xySzrllFPSNddck77++ut03nnnpcMOOyw98cQTjTIPdRs6dGj685//XHX/qaeeSg8//HCNef73f/83XXHFFQu9KiPsxvPnvEVLjTnF9ePj84wTQbNnzy7Ex3fSSSfl9QIAANCQWpWiPflCisDVqVOnNGTIkByUww9+8INc033DDTdUzbfFFluk73znO+nGG29s8HnmZdKkSalbt275BES0Gqhu2rRp+WTEd7/73dShQ4f/e+DMbqlBnTmxYi993XXXpS+++CIdc8wx+f6RRx6ZJkyYkE+GlB1yyCH5s7722msXqoyrrroqv/6Pf/zjGtMvvfTS1L59+/z3rFmz0n777ZceeeSRtNVWW6Xnnnsurbzyyunee+9Niy++eGpMJ598cho0aFDabLPNGnU55ro9AgBAM9X7lGF1Pj568MDUFNWVQ+tt0Llx48blvuw9e/bM96NGNIJWhObqIlhHzWlDz9MSffzxx7lGvPp5mKuvvjo3ay+L0Bc16yHC32qrrZb/fuGFF9Ibb7yRRo8eXVUL/tFHH1U978svv0wPPPBAuvXWW9Onn366QMu1xBJLfKuGvRzWy8s4bNiw9I9//CO//osvvphr5s8///z5ev1ys/3PP/883Xbbbenmm2+uemzKlCn5tePEziuvvFLjefF+amuREScKnnzyyfz3euutV7WNz89rxnuo3s0g1mG83zFjxlRNi2Utv35sy9GiIE6exGcAAACwSIE9QsZRRx2Vw97222+fp3311Ve5FnDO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5mXSpEmpW7duaeLEialr164LsyoAAIAW0CRe2S1rnVfS/ObQeh10LrL/008/nfr3719j+oABA/L0hp4HAAAAmqp6HXRu8uTJacqUKWnppZeuMb1nz57pk08+afB5ajN9+vR8q35mAwAAAFrkZd1at26da8SLMM+5556bmx6UbyussMI8lh4AAACaeGDv0qVL7lM+fvz4GtM//fTTtMwyyzT4PLU59dRTcz+B8m3s2LGL+K4BAACg4IE9BqLr169fHkm+ukceeSRtttlmDT5Pbdq3b5879Ve/AQAAQLNvEn/CCSeku+66K18fPfqZX3LJJenFF19M/+///b9GmQcAAACafWCP2us2bdrkW4hroMffP/vZz6rmGThwYPqf//mfdNppp6Xu3bunSy+9NN100035cmuNMQ8AAAA0+1Hi4xJq06ZNq3Wgt+oOO+ywfKtLQ84DAAAAzTqwR7/xcu06AAAA0MQv6wYAAAAsGIEdAAAACkhgBwAAgAIS2AEAAKCABHYAAAAoIIEdAAAACkhgBwAAgAIS2AEAAKCABHYAAAAoIIEdAAAACqhNYy8AAADQtPQ+ZVidj48ePLDBlgWaMzXsAAAAUEACOwAAABSQwA4AAAAFJLADAABAAQnsAAAAUEACOwAAABSQwA4AAAAFJLADAABAAQnsAAAAUEACOwAAABSQwA4AAAAFJLADAABAAQnsAAAAUEACOwAAABSQwA4AAAAFJLADAABAAbVp7AUAAICmqvcpw+p8fPTggQ22LEDzo4YdAAAACkhgBwAAgALSJB4AAJogzfGh+VPDDgAAAAUksAMAAEABCewAAABQQAI7AAAAFJDADgAAAAUksAMAAEABCewAAABQQAI7AAAAFJDADgAAAAUksAMAAEABCewAAABQQAI7AAAAFJDADgAAAAUksAMAAEABCewAAABQQAI7AAAAFJDADgAAAAXUprEXAAAAFkXvU4bV+fjowQOtYKBJUsMOAAAABSSwAwAAQAEJ7AAAAFBAAjsAAAAUkMAOAAAABSSwAwAAQEu4rNtzzz2Xnn766RrT2rdvn4466qga07755ps0fPjwNGbMmNSnT580YMCA1KpVq4rMAwAAAKmlB/YIz5deemnaZ599qqZ17NixxjxfffVV2nbbbdP48ePTFltskc4555y09tprp7vuuiu1bdu2XucBAACApqjeA3tYaaWV0kUXXTTXxwcPHpzGjRuX/vWvf6UlllgijR07Nq255prpr3/9azrmmGPqdR4AAABoiirSh/3LL79Mf/vb39LQoUPTm2+++a3Hb7rpplwDHyE7rLDCCmnnnXfO0+t7HgAAAGiKKhLYp06dmkaMGJGD8zrrrJNOOOGEqsdmzJiR3nnnnbT66qvXeE7cHzVqVL3OU5vp06enSZMm1bgBAABAs28Sv+uuu6aTTz45tWvXLt9/7LHH8kBwW265Zdp9993TlClTUqlUSt27d6/xvKglnzx5cv67vuapzbnnnpvOOuusenu/AAAA0CRq2KNGvRzWw9Zbb53WW2+99OCDD+b7nTp1yv/PGaqjprv8WH3NU5tTTz01TZw4seoW/d4BAACgRQw6N6cI8BGOy5d4W3HFFdO7775bY564H5dlq895ahPPixsAAAC0qBr2119/vcb91157Lb3wwgv5smtlu+22W7r55ptzf/LyIHV33313GjRoUL3PAwAAAE1RvdewH3vssalr1665GfyECRPSVVddlbbffvt0+OGHV83z61//Ot1zzz2pf//+6Yc//GG644470ne+85383PqeBwAAAJqieq9hj77qRxxxRJo1a1YOz3feeWe66667avRrX3rppdPIkSPT/vvvn6ZNm5YD9jPPPJM6d+5c7/MAAABAU1TvNeytWrVKO+64Y77VpVu3bumYY45pkHkAAACgqanIddgBAACARSOwAwAAQAEJ7AAAAFBAAjsAAAAUkMAOAAAALWGUeAAAWp7epwyr8/HRgwc22LIANBdq2AEAAKCABHYAAAAoIIEdAAAACkhgBwAAgAIS2AEAAKCABHYAAAAoIIEdAAAACkhgBwAAgAIS2AEAAKCABHYAAAAooDaNvQAAAABQNL1PGVbn46MHD6z4MgjsAAAALLwzu83j8YnW7kLSJB4AAAAKSGAHAACAAhLYAQAAoIAEdgAAACgggR0AAAAKSGAHAACAAnJZNwAAqJSWermrlvq+G5N13iwJ7AAANG+CDNBECewAAFSe0ExDsa3RjAjsAADNRO9ThtX5+OjBAxtsWQBYdAI7AAA0R2qarXOaPKPEAwAAQAEJ7AAAAFBAAjsAAAAUkMAOAAAABSSwAwAAQAEJ7AAAAFBALusGANBSuMwXQJOihh0AAAAKSGAHAACAAhLYAQAAoIAEdgAAACggg84BANSj3qcMq/Px0YMHWt8A9eXMbvN4fGKTXtdq2AEAAKCA1LADADSkZl4bBED9UcMOAAAABSSwAwAAQAEJ7AAAAFBAAjsAAAAUkMAOAAAABSSwAwAAQAEJ7AAAAFBAAjsAAAAUkMAOAAAABSSwAwAAQAEJ7AAAAFBAAjsAAAAUUJvGXgAAgPrW+5RhdT4+usN+db/AmRPrd4EAoCUG9gcffDCde+65acyYMalPnz7prLPOSptsskljLxYATS3ADR7YYMvSUljnANCCA/szzzyTBg4cmM4888y0yy67pKuuuipts8026cUXX0yrrbZaYy8eAE3Jmd0qVuPamMG10KG5guscAJqDJh3Yo2Y9Avp//dd/5fsXXHBBeuCBB/L/f/3rXxt78QCg+MFVaAaAwmrSgf3xxx9Pp59+eo1pO+ywQ7rnnnsabZkAmDv9igEAWkBgnzx5cpo0aVLq1atXjenLLLNMGjdu3FyfN3369HwrmzjxP7UW8VoADWWtMx6o8/FXOxxe9wuc+mGTLHv29Kl1Pj6pVanuF1iEfbWyrXPbmu+YfYt9qt8Sv6H1euywCMcl5eeWSnUf+7QqzWuOgoqg3b1793TDDTekffbZp2r6RRddlJvIT51a+8qN/u4xMB0AAAA0prFjx6bll1+++dWwd+nSJbVv3z5NmDChxvS437Nnz7k+79RTT00nnHBC1f3Zs2enzz//PPXo0SO1atVqgc+KrLDCCnkld+3aNTUkZVvntjXfMfsW+1S/JX5DHTs4ZnKs6BhZNlihSeaxqDePVuPLLbdcnfM12cDeunXrtOGGG6annnoqHXPMMVXTn3jiibTxxhvP9XkR8uNWXdTUL4r4gBp6A1G2dW5b8x2zb7FP9VviN9Sxg2Mmx4qOkWWD1GTzWLdu3eade1MTFkH99ttvT4888ki+f/PNN6cnn3wyHX300Y29aAAAALBImmwNe/jxj3+cRo8enQYNGpSbtkfN+WWXXZb69+/f2IsGAAAALTewl/ukn3TSSemLL75ISy65ZFpsscUarOw4QXDGGWd8q4m9sq1z25rvmH2LfarfEr+hjh0cMzlWdIwsG8hji6rJjhIPAAAAzVmT7sMOAAAAzZXADgAAAAUksAMAAEABNflB5xrCjBkz0ueff5569erVaMswffr0PLBeeRk+++yzfDm7JZZYIm2++eapY8eOFS0/3v/IkSPThAkTUocOHVLfvn3TqquumhpCXAnghRdeyGW3bds2rbDCCqlfv36pS5cuqbHEVQniM6n0ei+Cb775Jr355pv5OpHLL798g5b9ySefpKuvvjr96le/Sg1t1qxZafz48alnz54NOphleP3119OIESPy93unnXZKnTt3rvcy7Nfs1+Zkv9Yw7Nfs1yrJ8VpN9msNw35tiYodr2Ux6Bx1e+WVV0qtWrUqbbfddqVbbrmlNGPGjAZdZcOGDSstvvjiMThg6Ygjjii98cYbpSWXXDLfj1vfvn1Ln376aUXKnjhxYmn//fcvtWnTpqq88m3DDTcsjRw5slQpH3/8cV7n5fJat25d9XfHjh1Lp59+emn27Nmlxtom1lxzzYq89pQpU0o///nP8+vvsMMOpUceeaTG46NGjSptuummFSk7Xjs+19i+zj///PwZxPZVXu8HHHBAadasWfVe7syZM0tjx4791u2hhx4qrbbaalX3P/nkk3ov+4svvijdcccdVfcnTZpUOuyww0odOnTI73mJJZYoXXLJJaVKGTp0aOniiy+uun/NNdfk71v79u3zfmfVVVctjR8/vt7LtV+zX6ttm7Bfqz/2a/Zrjtccrzleqz9ftNDjtSCwz+dBTI8ePUr9+vXLG8TSSy9dOvnkk0tvvfVWqdIikK600kqlX/7yl6UHHnigtNFGG5XWW2+90qmnnlr68ssv8zLEtJNOOqki5e+6666lbbbZJp+oGDJkSGmVVVYpPfzww6V77723tPvuu5e6detWeueddypS9hZbbJHX+d1331367LPP8rqYPn16afTo0aVLL700lx3/N7cD2wMPPLC0wgor5M98++23zycqLrzwwgYpe5NNNsknSf7whz/kZYi/d9ttt9IzzzxTuummm/K2f8MNN9R7ufGe5jwhVNutEu97zvV5+OGHl5Zbbrm807/99ttLxx13XN4hjxgxoiIH9Msss0z+0QlxMmSppZbKn3f8Hdv9gAED8rZQ3+zX7Ndq2ybs1+r3O2a/Zr/meM3xWiU4Xiu1mOO1ILAv4EHMa6+9VjrhhBNKPXv2zD/EW2+9dT7j8vXXX1fkAxo3blwuq1yTPHz48HzyoHot5/3335+Xo77FWaIuXbqUJk+eXDXt+uuvLw0aNKjqftT4//SnP63I+45a9K+++mqu81x33XWlrbbaqt7LjhMQG2ywQZ232B4qcWAb21GcKYyTEmXXXnttPnv3+9//vqIH1Z9//nmpU6dOVev8xhtvzMsSrSzKLrvsstKee+5Z72WPGTMmtyI55phjSg8++GDV7fLLLy/17t276n6cOKhv1ddntJ5p27Zt6V//+leNeU477bTc0qQS21qcBKu+HpZddtka8zz22GP55FV9s1+zX7Nf+w/7tfplv+Z4bU6O1+qX47VSizpeC/qwL6A11lgjXXDBBWnw4MHprrvuSn/729/SgQcemI499tj0i1/8Ip1xxhn13s+0U6dOqVWrVvl+9I2IftOtW//feIExLfpT17fJkyenHj161OiP0bt37zRu3Liq+4ccckg67rjj6r3scv/wuvqIR//eadOmpUoYNWpU+ulPfzrXx2MMgejTX98++uijtOyyy6aVVlqpatr++++fllpqqTRo0KA4wZZ23HHHVAlffvllLnvxxRfP91dbbbW8HF27dq2aZ7311ktXXnllvZe94oorpueffz7tu+++eZu/8MIL83K8+uqr+f9tt902NYQxY8bkcSLWXnvtGtOjX9Ivf/nLei8v1vfHH3+c3nvvvbTyyivn8SFizIDoc1f+jsc2Hp97Jdmv2a8F+7X6Zb9mv+Z47T8cr9Uvx2up5R2vVeQ0QDMzrxrN6Ft79tlnl3bZZZeKNMGIpt/RJD2aYey33365ScZtt91W9XhMiz4clSi7c+fONZqWRN/qKK/svvvuK+2xxx71Xna0KFh55ZVLRx99dK39QV566aXS2muvnZuaVcL6669feu655+b6eKVquaPJf6zz2sZJiNYV0erg0EMPrUjZ0WojWm9MnTo133///fdLP/nJT2rMc8899+Qm8pUSLQyOOuqo3A8o1n8lm+iWRRmxrUXtfXT1iJr+b7755lvvO7qHVEJs43369MljVcR37uCDDy4df/zxuZVJbOfRBWbw4MH1Xq79mv3agm4TC8t+zX7Nfs3xmuO1+uN47ZkWdbwWBPb50BChoS4XXHBBjYHeogn8YostVlp99dVLvXr1ygEvmupXQpyIiCYn0cQjBh9r165d6YUXXsiPxca6+eabl55//vmKlP3ss8/m9xfvNQJcDNwRTTijv0qsi+hfXb25fn2KptjRN2Zu3n777RpdA+pTnBCJbha1iUHYIrRXanuMH9Q//elPc308wvTf//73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)

```
<Figure size 1200x400 with 1 Axes>
```

```
release range: 1997-06-30 00:00:00 to 2026-12-01 00:00:00
future-dated releases: 1 (unreleased or coming-soon games have no real label)
```


## 13. Developer clustering (matters for train/test splits)


`In [19]`

```python
if COL['dev']:
    d = split_items(gg[COL['dev']]).str[0].str.strip()
    d = d[d != '']
    cnt = d.value_counts()
    print(f'distinct first-listed developers: {len(cnt):,}; largest has {cnt.iloc[0]:,} games ({cnt.index[0]})')
    print(f'developers with exactly 1 game: {(cnt == 1).mean()*100:.1f}%')
    games_from_big = cnt[cnt >= 5].sum() / cnt.sum() * 100
    print(f'share of games from developers with >=5 games: {games_from_big:.1f}%')
    print(cnt.head(10).to_string())
    print('Use a developer-grouped split (e.g. GroupKFold on developer) to avoid leaking a studio across train and test.')
```

**Output:**

```
distinct first-listed developers: 70,458; largest has 232 games (EroticGamesClub)
developers with exactly 1 game: 76.5%
share of games from developers with >=5 games: 25.3%
Developers
EroticGamesClub             232
Choice of Games             180
Boogygames Studios          157
Laush Dmitriy Sergeevich    150
Bully Revenge Studios       149
Creobit                     139
Cyber Keks                  125
Gamesforgames               124
Hosted Games                119
KOEI TECMO GAMES CO.        115
Use a developer-grouped split (e.g. GroupKFold on developer) to avoid leaking a studio across train and test.
```


## 14. Overlap with the project's current Steam data (optional)


`In [24]`

```python
if PROJECT_STEAM_PATH and PROJECT_STEAM_ID_COL and COL['id']:
    mine = pd.read_parquet(PROJECT_STEAM_PATH) if PROJECT_STEAM_PATH.endswith('.parquet') else pd.read_csv(PROJECT_STEAM_PATH, low_memory=False)
    a = set(pd.to_numeric(df[COL['id']], errors='coerce').dropna().astype(int))
    b = set(pd.to_numeric(mine[PROJECT_STEAM_ID_COL], errors='coerce').dropna().astype(int))
    print(f'this file: {len(a):,} ids | project data: {len(b):,} ids | in both: {len(a & b):,} | only in this file: {len(a - b):,}')
else:
    print('Set PROJECT_STEAM_PATH and PROJECT_STEAM_ID_COL in section 1 to run this check.')
```

**Output:**

```
this file: 125,855 ids | project data: 89,618 ids | in both: 88,816 | only in this file: 37,039
```


## 15. Export and summary


`In [21]`

```python
profile.to_csv('steam_column_report.csv', index=False)
export_cols = [c for c in df.columns if c.startswith('x_')] + [v for k, v in COL.items() if v and k not in ('reviews_txt', 'notes')]
export_cols = list(dict.fromkeys(export_cols))
try:
    df[export_cols].to_parquet('steam_analysis_frame.parquet', index=False)
    print('wrote steam_analysis_frame.parquet')
except Exception as e:
    df[export_cols].to_csv('steam_analysis_frame.csv', index=False)
    print('parquet unavailable (', e, ') so wrote steam_analysis_frame.csv')
print('wrote steam_column_report.csv')

print('\n=== SUMMARY ===')
print(f'rows: {len(df):,} | columns loaded: {df.shape[1]}')
print(f'game-like rows: {int(df["x_is_game_row"].sum()):,}')
if 'x_n_rev' in df:
    for fl in (50, 100, 1000):
        print(f'game rows with >={fl} reviews: {int(((df["x_n_rev"] >= fl) & df["x_is_game_row"]).sum()):,}')
if 'x_release' in df:
    print('release range:', df['x_release'].min(), 'to', df['x_release'].max())
```

**Output:**

```
wrote steam_analysis_frame.parquet
wrote steam_column_report.csv

=== SUMMARY ===
rows: 125,855 | columns loaded: 49
game-like rows: 117,711
game rows with >=50 reviews: 30,623
game rows with >=100 reviews: 22,803
game rows with >=1000 reviews: 7,209
release range: 1997-06-30 00:00:00 to 2026-12-01 00:00:00
```


`In [25]`

```python
new_ids = set(df[COL['id']]) - b          # games only in this file
newdf = df[df[COL['id']].isin(new_ids) & df['x_is_game_row']]
print(len(newdf), 'new game-like rows')
print(newdf['x_year'].value_counts().sort_index().tail(8))
print('with >=50 reviews:', int((newdf['x_n_rev'] >= 50).sum()))
```

**Output:**

```
28900 new game-like rows
x_year
2019     1150
2020      258
2021     2204
2022     2356
2023      853
2024      419
2025    17525
2026     3306
Name: count, dtype: int64
with >=50 reviews: 3015
```


`In [ ]`

```python

```

