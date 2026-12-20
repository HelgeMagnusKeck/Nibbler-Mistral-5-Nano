"""Text the model writes itself, for the dense_w4 calibration corpus (2026-12-10, branch pr-w4pub; corpus.py (c)).

About 600 prompts made here from templates (seeded, deterministic): new code in 11 languages (C++, C#, JavaScript,
TypeScript, Python, Rust, Go, Java, SQL, PowerShell, shell), code taken from the allowed sources (Python stdlib,
Nibbler) to explain / port / test / review, think-then-code, explanations and other prose, German and Chinese, and
agent tasks: a system prompt, tool schemas defined here (three naming styles) and a workspace the tools act on (a
Python stdlib package or Nibbler's repo, both read as text, or an empty folder); file tools are computed here on an
in-memory copy, commands are simulated. Agents run for up to --steps requests; one still calling tools then gets a
user message asking for the answer (as a user who interrupts) and one more request.

Sent to a Nibbler server that runs WITHOUT dense_w4 (so the old side file does not shape the text): OpenAI-style
/v1/chat/completions, --jobs conversations at once, thinking per prompt off / low / high (reasoning_effort), sampling
the server's default or temperature 0.7, a seed per request. Each finished conversation is rendered by the server's
/apply-template (the Qwen4 chat format the model reads: tool schemas in the system turn, <think>, tool calls, tool
turns; the trailing generation prompt cut off) and appended to the JSONL file; a rerun skips the ids it holds.

usage: python -I generate.py --out gen.jsonl [--url http://127.0.0.1:8087] [--jobs 8] [--first N] [--only cat,..]
       python -I generate.py --list      the prompts' categories, efforts and languages, no server needed
"""
import argparse, ast, concurrent.futures, difflib, fnmatch, json, os, random, re, sys, threading, time, urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import corpus as C   # noqa: E402  (the allowed sources and the scrubbing)

SEED = 20261210

# ================================================================================================ languages and tasks
LANGS = {   # name: (how a prompt names it, test framework, weight)
    'C++': ('C++20', 'GoogleTest', 2.0), 'C#': ('C# 12', 'xUnit', 1.5), 'JavaScript': ('JavaScript (ES2023, Node 22)', 'node:test', 1.0),
    'TypeScript': ('TypeScript 5', 'Vitest', 1.2), 'Python': ('Python 3.12', 'pytest', 1.5), 'Rust': ('Rust', 'cargo test', 1.2),
    'Go': ('Go 1.22', 'the testing package', 1.0), 'Java': ('Java 21', 'JUnit 5', 1.0),
}
GEN_TASKS = [
    'an LRU cache whose entries also expire after a time-to-live',
    'a token-bucket rate limiter that is safe to use from several threads',
    'a parser for INI files with sections, comments and quoted values',
    'a function that merges overlapping intervals',
    'a binary min-heap priority queue with decrease-key',
    'a CSV reader that handles quoted fields, escaped quotes and newlines inside fields',
    'a retry helper with exponential backoff, jitter and a cancellation option',
    'a trie for autocomplete that returns the k most frequent completions of a prefix',
    'a small typed event bus with subscribe, unsubscribe and publish',
    'a bounded blocking queue with timeouts on put and take',
    'a JSON pretty-printer written without a JSON library',
    'the Levenshtein distance with a two-row table, plus a function that lists the edit operations',
    'a topological sort that reports a cycle with the nodes on it',
    'a URL query-string parser and builder with percent-encoding',
    'a ring buffer that overwrites the oldest element when full',
    'debounce and throttle helpers',
    'a cache-blocked matrix multiplication and a naive one to compare against',
    "Dijkstra's shortest paths on an adjacency list, returning the path as well as the distance",
    'a semantic version parser and comparator (with pre-release rules)',
    'a tokenizer and recursive-descent evaluator for arithmetic expressions with variables',
    'a Bloom filter sized from the expected count and the false-positive rate',
    'a consistent-hashing ring with virtual nodes',
    'a function that formats a table of rows as aligned Markdown',
    'an in-memory key-value store with snapshots and rollback',
    'a command-line argument parser for flags, options with values and positional arguments',
    'a union-find (disjoint set) with path compression and union by rank',
    'an HTTP/1.1 request-line and header parser that rejects malformed input',
    'a base64 encoder and decoder',
    'a UTF-8 validator that reports the byte offset of the first error',
    'an object pool with a maximum size and a reset hook',
    'a memoization helper with a size limit and statistics',
    'a k-way merge of sorted sequences',
    'a sliding-window moving average and moving median',
    'a state machine for an order workflow (draft, submitted, paid, shipped, cancelled) that rejects invalid transitions',
    'a line diff of two texts based on the longest common subsequence',
    'a streaming word-frequency counter for files larger than memory',
    'a money type that stores cents and rounds half to even',
    'a scheduler that runs periodic jobs with a cron-like spec (minute, hour, weekday)',
    'a simple dependency-injection container with singleton and transient lifetimes',
    'a file-tree walker that skips ignored patterns like .gitignore does (simplified)',
    'a fixed-size thread pool with a futures-style result',
    'a rolling log file writer that rotates by size and keeps the last N files',
    'a validator for IBAN numbers',
    'a function that converts Roman numerals to integers and back',
    'a sparse matrix in compressed sparse row form with matrix-vector multiplication',
    'a generic result/either type with map and and_then',
    'a priority-based task queue with aging so low-priority tasks do not starve',
    'a parser for durations like "1h30m15s" and a formatter back',
    'a matrix determinant and inverse by Gaussian elimination with partial pivoting',
    'an undo/redo history for a drawing app',
    'a quadtree for points with insert and range query',
    'a function that splits a text into sentences, handling abbreviations like "e.g." and "Dr."',
    'a leaky-bucket traffic shaper',
    'an A* path search on a grid with diagonal moves',
    'a circular doubly linked list with iterators',
    'a minimal unit-test runner that discovers and runs test functions and reports failures',
    'a hex dump utility function like xxd',
    'a word-wrap function that respects a maximum width and does not break words unless they are too long',
    'a percentile estimator (P50, P95, P99) over a stream of latencies',
    'a calendar helper that lists the working days between two dates, skipping given holidays',
]
SQL_TASKS = [
    'Design tables for a library (books, members, loans) with keys and constraints, then write a query listing overdue loans with the member and the days overdue.',
    'Write a query that returns the top three products by revenue in each category, using window functions.',
    'Write a recursive CTE that lists an employee hierarchy with the depth and the path of each person.',
    'Write a PostgreSQL upsert for a table of daily page views per URL.',
    'Write a query for the 7-day moving average of sales per store.',
    'Find the customers who ordered in every month of 2025.',
    'Remove duplicate rows from a contacts table, keeping the newest row per e-mail address; show the query and explain it.',
    'Pivot monthly order totals into one column per month (SQL Server).',
    'Write a safe PostgreSQL migration that splits a full_name column into first_name and last_name.',
    'Gaps and islands: find runs of consecutive login days per user and the longest run.',
    'Compute the median order value per country in PostgreSQL.',
    'Create a SQLite view of active subscriptions with their next billing date.',
    'Write a T-SQL stored procedure that transfers money between two accounts in a transaction with proper error handling.',
    'Find orders whose stored total does not match the sum of their order lines.',
    'Explain INNER, LEFT, RIGHT and FULL joins with a small example schema and one query each.',
    'List the tables of a PostgreSQL database with their row estimates and sizes.',
    'Design a schema for tags on articles (many-to-many) and write a query for articles that carry all of a given set of tags.',
    'Rank players by score with ties (DENSE_RANK) and show the gap to the next better player.',
    'Find overlapping hotel bookings for the same room.',
    'Design the tables for a multi-tenant SaaS app (tenants, users, roles, permissions) and write the query that checks a permission.',
    'Write the indexes that help a query filtering orders by customer and date range and sorting by date; explain why.',
    'Write a query that returns, per day, the number of new users and the running total.',
]
PS_TASKS = [
    'a script that finds the 20 largest files under a folder and prints them as a table with sizes in MB',
    'a function Invoke-WithRetry that retries a script block with exponential backoff',
    'a script that checks whether a list of TCP ports is open on several hosts, in parallel',
    'a script that archives log files older than 30 days into one zip per month',
    'a function that compares two folders and lists files that are missing or differ by SHA-256 hash',
    'a script that lists installed programs from the registry with version and publisher, sorted by name',
    'a script that watches a folder and logs created, changed and deleted files with timestamps',
    'a script that calls a paged REST API and writes all items to one JSON file',
    'a module with Get-IniValue and Set-IniValue for simple INI files',
    'a script that reports free disk space on all drives and warns below 10 %',
    'a Pester test file for a function that parses semantic versions',
    'a script that downloads the URLs listed in a text file in parallel with ForEach-Object -Parallel',
    'a script that summarizes the Windows event log errors of the last 24 hours by source',
    'a script that renames photos to their capture date, with a -WhatIf mode',
    'a function that converts a CSV file to a formatted Excel-friendly UTF-8 CSV with a chosen delimiter',
    'a script that creates a scheduled task that runs a backup script every night',
]
SH_TASKS = [
    'a backup script using rsync that keeps the last 7 daily snapshots with hard links',
    'a script that parses -v, -o FILE and -n COUNT with getopts and prints a usage message',
    'a script that finds duplicate files by checksum',
    'a script that follows a log file and posts every line containing ERROR to a webhook with curl',
    'a script that renames files to lower case and replaces spaces with underscores, with a dry-run mode',
    'a script that checks when the TLS certificates of a list of hosts expire',
    'a script that resizes all images in a folder with ImageMagick, in parallel with xargs -P',
    'a script that restarts a process when it dies and logs each restart',
    'a script that prints the 10 most frequent client addresses in an nginx access log',
    'a git pre-commit hook that runs a formatter and rejects trailing whitespace',
    'an idempotent script that sets up a Python virtual environment and installs requirements',
    'a script that splits a large CSV file into files of 10,000 rows each, keeping the header',
    'a small logging library (info, warn, error with colours) and a trap that cleans up temporary files',
    'an awk program that sums the columns of a CSV grouped by a key column',
    'a script that waits until a TCP port answers, with a timeout',
    'a script that prints disk usage per directory below a path, sorted, human-readable',
]
CODE_FORMS = ['Write {L} code for {t}.', 'In {L}, implement {t}.', 'I need {t} in {L}.', 'Can you write {t}? Use {L}.',
              '{L}: {t}.', 'Please implement {t} in {L}.', 'Show me {t} written in {L}.']
CODE_EXTRAS = ['Include doc comments.', 'Add a few unit tests with {T}.', 'Keep it short and idiomatic.',
               'Explain the design briefly, then give the code.', 'Output only the code.',
               'Handle errors properly and document the edge cases.', 'Add a small usage example.',
               'Make it generic where that makes sense.', 'Mention the time and space complexity.', '']
THINK_TASKS = [
    'Implement a lock-free multi-producer single-consumer queue in {L} and argue why it is correct.',
    'Find the length of the longest subarray whose sum is k (negative numbers allowed). Reason about the approach first, then implement it in {L} with tests.',
    'Implement an interval tree with insert, delete and overlap queries in {L}.',
    'Design a rate limiter for an API gateway that allows bursts but limits the average rate per client. Discuss the trade-offs, then implement the core in {L}.',
    'Decide whether a string of brackets of several kinds can be made balanced by at most one swap of two characters. Work out the cases, then implement it in {L}.',
    'In how many ways can a 3 x n board be tiled with 2 x 1 dominoes? Derive the recurrence, then implement it in {L} with arithmetic modulo 1e9+7.',
    'Implement the Aho-Corasick algorithm in {L}.',
    'Implement a persistent (immutable) balanced search tree map in {L}.',
    'Find the k-th smallest element of the union of two sorted arrays in O(log k). Explain why it works, then implement it in {L}.',
    'Implement an LFU cache with O(1) get and put in {L}.',
    'Write a sudoku solver in {L} using constraint propagation and backtracking.',
    'Implement a regular expression matcher for ., *, + and ? in {L} without a regex library.',
    'Detect a cycle in a linked list and return the node where it begins; prove why the method works and implement it in {L}.',
    'Implement a work-stealing thread pool in {L}.',
    "Implement Dinic's maximum flow in {L} and use it for maximum bipartite matching.",
    'Implement a skip list with insert, delete and search in {L}.',
    'Implement a B-tree of minimum degree t with insert and search in {L}.',
    'Given the busy intervals of several people, find the earliest common free slot of length d between 9:00 and 17:00. Think it through, then implement it in {L}.',
    'Implement the leader-election part of Raft as a state machine with simulated messages and timers in {L}.',
    'Implement a mark-and-sweep garbage collector for a toy object graph in {L}.',
    'Compute the convex hull of a set of points (monotone chain), handling collinear and duplicate points, in {L}.',
    'Implement a Huffman encoder and decoder in {L}.',
    'Implement an integer square root without floating point in {L} and prove that the loop terminates.',
    'Count the inversions of an array in O(n log n) in {L}.',
    'Implement a concurrent hash map with lock striping in {L}.',
    'Schedule tasks with dependencies and durations on N workers to finish as early as possible (critical path first). Explain the heuristic, then implement it in {L}.',
    'Implement the Knuth-Morris-Pratt search in {L} and explain the failure function.',
    'Implement a segment tree with lazy propagation for range add and range sum in {L}.',
    'Implement a JSON parser in {L} with precise error positions.',
    'Solve 0/1 knapsack for 40 items with huge weights by meet in the middle, in {L}.',
    'Implement a rope for text editing (insert, delete, index) in {L}.',
    "Find the strongly connected components of a directed graph with Tarjan's algorithm in {L}.",
    'Implement LZ77 compression and decompression in {L}.',
    'Implement checked addition and multiplication of 64-bit integers that detect overflow, in {L}, and explain the conditions.',
    'Compute Fibonacci numbers modulo m by matrix exponentiation in {L}.',
    'Implement a lock-free single-producer single-consumer ring buffer in {L} with correct memory ordering, and explain the ordering.',
    'Merge k sorted linked lists in O(n log k) in {L}.',
    'Implement a trie-based IP routing table with longest-prefix match in {L}.',
]
THINK_PLAIN = [
    'How many trailing zeros does 100! have, and why? Then do the same in base 12.',
    'Prove that the square root of 2 is irrational, then explain the proof to a 12-year-old.',
    'You have 12 coins, one of which is heavier or lighter, and a balance scale. Find the odd coin and whether it is heavier or lighter in three weighings.',
    'Estimate how much data a city of one million people uploads to the internet per day. Show your assumptions.',
    'A train leaves at 9:00 at 80 km/h; a second one leaves the same station at 9:30 at 110 km/h on the same track. When and where does the second catch up? Check your answer.',
    'Is 2^61 - 1 prime? Explain how you would check it and what is known.',
    'Three people check into a hotel room for 30 dollars... (the missing dollar riddle). Explain carefully where the reasoning goes wrong.',
    'What is the expected number of rolls of a fair die until two sixes in a row? Derive it.',
    'A database table has 50 million rows and queries by (customer_id, created_at) are slow. Reason through the possible causes and fixes before you recommend one.',
    'Our service p99 latency doubled after a deploy that only changed logging. Think about what could cause that and how to find out.',
    'Should a small team choose a monorepo or several repositories for five services? Weigh the arguments and decide.',
    'Find all integer solutions of x^2 - y^2 = 2025.',
]
PROSE_TASKS = [
    'Explain the difference between processes and threads, and when to use which.',
    'Explain how a B-tree index speeds up a database query.',
    'What is false sharing, and how do you avoid it?',
    'Explain the CAP theorem with a concrete example.',
    'Compare REST and gRPC for internal services.',
    'Explain how TLS establishes a secure connection, step by step.',
    'What happens when you type a URL into a browser and press Enter? Keep it to the important steps.',
    'Explain git rebase versus git merge, and when each is the better choice.',
    'Explain what a memory model is in C++ and why acquire/release matters.',
    'How does garbage collection in the JVM work, roughly? Mention generations.',
    'Explain eventual consistency to a product manager.',
    'Explain how quantization makes large language models smaller and what it costs.',
    'What is the difference between latency and throughput? Give examples from storage and networks.',
    'Explain dependency injection and why people use it.',
    'Explain how a hash table handles collisions; compare chaining and open addressing.',
    'What are the SOLID principles? One short example each.',
    'Explain how virtual memory and page tables work.',
    'Explain how a GPU differs from a CPU and what kinds of work suit it.',
    'Explain Big-O notation with everyday examples.',
    'Explain how public-key cryptography lets two strangers agree on a secret.',
    'Write a README for a command-line tool called tidyup that sorts files in a folder into subfolders by type.',
    'Write a good commit message for a change that fixes a race condition in a connection pool, with a body.',
    'Write release notes for version 2.3 of a note-taking app: three features, four fixes, one breaking change.',
    'Write a polite e-mail declining a meeting and proposing two other times.',
    'Write a short story (about 400 words) about a lighthouse keeper who finds a message in a bottle.',
    'Write a poem about debugging late at night.',
    'Summarize the main causes of the First World War in about 200 words.',
    'Explain photosynthesis to a ten-year-old.',
    'Give me a three-day itinerary for a first visit to Rome.',
    'Explain how a bicycle stays upright.',
    'What should I consider when choosing a laptop for software development?',
    'Write a code review comment that points out a missing null check, kindly and clearly.',
    'Describe the water cycle and how climate change affects it.',
    'Write a cover letter for a junior backend developer position.',
    'Compare SQLite, PostgreSQL and MongoDB for a small web app.',
    'Explain what an API rate limit is and how clients should handle HTTP 429.',
    'Write an incident postmortem for a 40-minute outage caused by an expired certificate.',
    'Explain the difference between unit, integration and end-to-end tests, and how many of each a project needs.',
    'Give a recipe for a simple vegetable curry for four people.',
    'Explain how compound interest works with a worked example.',
    'What is the difference between weather and climate?',
    'Write a short product description for a reusable water bottle that keeps drinks cold for 24 hours.',
    'Write a user story with acceptance criteria for exporting a report as PDF.',
    'Explain the Unicode encodings UTF-8, UTF-16 and UTF-32 and when each is used.',
    'Explain how a compiler turns source code into machine code, stage by stage.',
    'Write documentation for a function retry(fn, attempts, delay) in the style of a library reference.',
    'Explain the trade-offs of microservices versus a modular monolith.',
    'Explain how DNS resolution works, including caching.',
    'Explain what makes a good variable name, with good and bad examples.',
    'Explain how mixture-of-experts language models route tokens to experts.',
]
DE_TASKS = [
    'Schreibe eine Python-Funktion, die prüft, ob eine Zeichenkette ein gültiges Datum im Format TT.MM.JJJJ ist, mit Tests.',
    'Implementiere in C++20 einen thread-sicheren Zähler mit std::atomic und erkläre die Speicherordnung.',
    'Schreibe ein PowerShell-Skript, das alle Dateien eines Ordners nach Änderungsdatum in Unterordner pro Monat verschiebt.',
    'Schreibe eine TypeScript-Funktion, die deutsche Postleitzahlen und Telefonnummern validiert.',
    'Schreibe in C# eine Klasse für ein Bankkonto mit Einzahlung, Abhebung und Überweisung, inklusive Ausnahmen.',
    'Schreibe eine SQL-Abfrage, die pro Kunde den Umsatz des letzten Jahres und den Anteil am Gesamtumsatz zeigt.',
    'Implementiere in Rust einen einfachen Parser für Rechenausdrücke mit Klammern.',
    'Schreibe ein Bash-Skript, das täglich eine Sicherung eines Verzeichnisses anlegt und alte Sicherungen löscht.',
    'Schreibe in Go einen kleinen HTTP-Server mit einem Endpunkt /health und sauberem Herunterfahren.',
    'Schreibe in Java eine Methode, die einen Text in Wörter zerlegt und die zehn häufigsten zählt.',
    'Erkläre den Unterschied zwischen Prozessen und Threads.',
    'Erkläre, wie eine Hashtabelle funktioniert und was bei Kollisionen passiert.',
    'Was ist der Unterschied zwischen TCP und UDP? Nenne Beispiele.',
    'Erkläre Git-Branches und den Unterschied zwischen merge und rebase.',
    'Erkläre einem Anfänger, was eine Variable in der Programmierung ist.',
    'Was sind die Vor- und Nachteile von Microservices?',
    'Erkläre, wie ein Sprachmodell Text erzeugt, in einfachen Worten.',
    'Erkläre, wie Public-Key-Verschlüsselung funktioniert.',
    'Was ist Rekursion? Erkläre es mit einem Beispiel in Python.',
    'Erkläre die Begriffe Latenz und Durchsatz anhand von Beispielen.',
    'Schreibe eine höfliche E-Mail an einen Vermieter wegen einer defekten Heizung.',
    'Beschreibe die wichtigsten Sehenswürdigkeiten in Berlin für einen Wochenendbesuch.',
    'Schreibe eine kurze Geschichte über einen Roboter, der Gärtner werden möchte.',
    'Fasse die Geschichte der Deutschen Einheit in etwa 200 Wörtern zusammen.',
    'Gib mir ein Rezept für Kartoffelsuppe für vier Personen.',
    'Schreibe eine Stellenanzeige für eine Softwareentwicklerin oder einen Softwareentwickler in einem kleinen Team.',
    'Erkläre, wie eine Wärmepumpe funktioniert.',
    'Schreibe ein Gedicht über den Herbst.',
    'Welche Tipps hast du für ein gutes Code-Review?',
    'Schreibe die README-Datei für ein Kommandozeilenwerkzeug, das Bilder verkleinert.',
    'Erkläre, was ein Deadlock ist und wie man ihn vermeidet.',
    'Erkläre die Unterschiede zwischen SQL- und NoSQL-Datenbanken.',
    'Schreibe Release Notes für Version 1.4 einer Notiz-App.',
    'Erkläre den Begriff technische Schulden und wie ein Team damit umgehen sollte.',
    'Wie plane ich eine Radtour entlang der Mosel? Gib praktische Hinweise.',
    'Erkläre, warum der Himmel blau ist.',
    'Schreibe Unit-Tests in Python für eine Funktion, die Brutto- und Nettopreise mit 19 % Mehrwertsteuer umrechnet.',
    'Erkläre den Unterschied zwischen Kompilieren und Interpretieren.',
    'Schreibe eine kurze Anleitung, wie man unter Windows Umgebungsvariablen setzt.',
    'Erkläre, wie ein Garbage Collector arbeitet.',
]
ZH_TASKS = [
    '用 Python 写一个函数，判断一个字符串是否是合法的 IPv4 地址，并附上测试。',
    '用 C++20 实现一个线程安全的单例，并解释为什么是线程安全的。',
    '用 JavaScript 写一个防抖函数和一个节流函数，并说明区别。',
    '用 Go 写一个并发下载多个 URL 的程序，限制同时下载的数量。',
    '用 Rust 实现一个简单的命令行待办事项工具，数据保存在 JSON 文件中。',
    '写一个 SQL 查询，找出每个部门工资最高的三名员工。',
    '用 C# 写一个 LRU 缓存类，并写几个单元测试。',
    '用 Java 实现二分查找，并处理重复元素，返回第一个出现的位置。',
    '写一个 Bash 脚本，统计一个目录下每种文件扩展名的文件数量。',
    '用 TypeScript 定义一个泛型的 Result 类型，并写使用示例。',
    '解释进程和线程的区别。',
    '解释 TCP 三次握手和四次挥手。',
    '什么是数据库索引？它为什么能加快查询？',
    '解释一下 Git 的 rebase 和 merge 有什么区别。',
    '用通俗的语言解释什么是大语言模型。',
    '解释什么是死锁，以及如何避免。',
    '解释 HTTP 和 HTTPS 的区别。',
    '什么是微服务架构？它有哪些优缺点？',
    '解释 Python 中的装饰器，并给出例子。',
    '解释哈希表的原理以及冲突的处理方法。',
    '写一封邮件，礼貌地向同事请教一个技术问题。',
    '介绍一下北京的主要名胜古迹，适合三天的行程。',
    '写一首关于春天的短诗。',
    '写一个小故事：一只想学编程的猫。',
    '简要介绍中国四大发明。',
    '给出一个番茄炒蛋的做法。',
    '解释什么是光合作用，用小学生能听懂的话。',
    '如何准备一次技术面试？给出具体建议。',
    '写一份命令行工具的 README，这个工具用于批量重命名文件。',
    '解释什么是技术债务，团队应该如何管理它。',
    '比较 SQLite、PostgreSQL 和 MongoDB 的适用场景。',
    '解释什么是量化，为什么它能让大模型更小更快。',
    '写一段代码评审意见，指出一个函数缺少错误处理，语气要友好。',
    '解释 CPU 缓存的工作原理以及为什么局部性很重要。',
    '解释单元测试、集成测试和端到端测试的区别。',
    '用 Python 实现快速排序，并分析时间复杂度。',
    '解释 Unicode 和 UTF-8 的关系。',
    '写一份版本 2.0 的发布说明，包含新功能和修复的问题。',
    '解释什么是负载均衡，常见的算法有哪些？',
    '解释为什么天空是蓝色的。',
]
SNIPPET_TASKS = [
    ('Explain what this code does, step by step.', None),
    ('Add type hints and a docstring to this code. Return the complete code.', 'py'),
    ('Write unit tests for this code with {T}.', 'port'),
    ('Port this code to {L}. Keep the behaviour the same and mention anything that does not translate directly.', 'port'),
    ('Review this code: point out bugs, unclear parts, edge cases and possible improvements.', None),
    ('Rewrite this code to be easier to read without changing its behaviour. Return the complete code.', None),
    ('Summarize what this code is for in five bullet points, then name the one thing you would test first.', None),
    ('Add comments to this code that explain why, not what. Return the complete code.', None),
    ('What is the time and space complexity of this code? Explain.', None),
    ('Find a way this code could fail on unusual input and show a minimal fix.', None),
]
SNIPPET_ZH_DE = [('请解释这段代码的作用，并指出可能的问题。', 'zh'), ('Erkläre, was dieser Code macht, und nenne mögliche Probleme.', 'de')]

# ================================================================================================ tools
# canonical op -> per style: (tool name, description, {canonical arg: (style arg name, JSON type, description, required)})
TOOLSETS = {
    'snake': {
        'read': ('read_file', 'Read a text file from the workspace. Returns numbered lines, at most 100 unless limit says '
                 'otherwise; use offset to continue.', {
                     'path': ('path', 'string', 'File path, absolute or relative to the workspace root', True),
                     'offset': ('offset', 'integer', 'First line to return, 1-based', False),
                     'limit': ('limit', 'integer', 'Number of lines to return', False)}),
        'list': ('list_dir', 'List the entries of a directory; directories end with a slash.', {
            'path': ('path', 'string', 'Directory path', True)}),
        'glob': ('find_files', 'Find files whose path matches a glob pattern such as **/*.py.', {
            'pattern': ('pattern', 'string', 'Glob pattern', True)}),
        'grep': ('grep', 'Search file contents with a regular expression. Returns path:line: text for each match.', {
            'pattern': ('pattern', 'string', 'Regular expression', True),
            'path': ('path', 'string', 'File or directory to search (default: the workspace root)', False),
            'include': ('include', 'string', 'Only files whose name matches this glob, e.g. *.py', False)}),
        'edit': ('edit_file', 'Replace an exact piece of text in a file. old_text must occur exactly once unless '
                 'replace_all is true.', {
                     'path': ('path', 'string', 'File path', True), 'old': ('old_text', 'string', 'Text to replace', True),
                     'new': ('new_text', 'string', 'Replacement text', True),
                     'all': ('replace_all', 'boolean', 'Replace every occurrence', False)}),
        'write': ('write_file', 'Create a file or overwrite it with the given content.', {
            'path': ('path', 'string', 'File path', True), 'content': ('content', 'string', 'Full file content', True)}),
        'bash': ('run_command', 'Run a shell command in the workspace root and return its output and exit code.', {
            'command': ('command', 'string', 'The command line', True),
            'timeout': ('timeout_ms', 'integer', 'Time limit in milliseconds', False)}),
    },
    'caps': {
        'read': ('Read', 'Reads a file. By default the first 100 lines, each prefixed with its line number; pass offset and '
                 'limit for other parts. Paths should be absolute.', {
                     'path': ('file_path', 'string', 'Absolute path of the file', True),
                     'offset': ('offset', 'number', 'Line number to start from', False),
                     'limit': ('limit', 'number', 'Number of lines to read', False)}),
        'glob': ('Glob', 'Returns the files matching a glob pattern, for example src/**/*.ts.', {
            'pattern': ('pattern', 'string', 'The glob pattern', True),
            'path': ('path', 'string', 'Directory to search in', False)}),
        'grep': ('Grep', 'Searches file contents with a regular expression and returns matching lines with file and '
                 'line number.', {
                     'pattern': ('pattern', 'string', 'Regular expression', True),
                     'path': ('path', 'string', 'File or directory to search', False),
                     'include': ('glob', 'string', 'Glob that file names must match', False)}),
        'edit': ('Edit', 'Performs an exact string replacement in a file. Fails when old_string is missing or not unique '
                 '(unless replace_all).', {
                     'path': ('file_path', 'string', 'Absolute path of the file', True),
                     'old': ('old_string', 'string', 'The text to replace', True),
                     'new': ('new_string', 'string', 'The new text', True),
                     'all': ('replace_all', 'boolean', 'Replace all occurrences', False)}),
        'write': ('Write', 'Writes a file, replacing it if it exists.', {
            'path': ('file_path', 'string', 'Absolute path of the file', True),
            'content': ('content', 'string', 'The content to write', True)}),
        'bash': ('Bash', 'Executes a shell command and returns stdout and stderr.', {
            'command': ('command', 'string', 'The command to execute', True),
            'description': ('description', 'string', 'What the command does, in a few words', False)}),
        'todo': ('TodoWrite', 'Replaces the task list for the current job; use it to plan multi-step work.', {
            'todos': ('todos', 'array', 'The tasks, each {"content": ..., "status": "pending|in_progress|completed"}', True)}),
    },
    'lower': {
        'read': ('read', 'Read a file from the local filesystem. Output has line numbers; up to 100 lines unless limit '
                 'is given.', {
                     'path': ('filePath', 'string', 'The absolute path to the file', True),
                     'offset': ('offset', 'number', 'Line to start reading from (1-based)', False),
                     'limit': ('limit', 'number', 'Number of lines to read', False)}),
        'list': ('list', 'Lists files and directories in a path.', {
            'path': ('path', 'string', 'The directory to list', True)}),
        'glob': ('glob', 'Fast file pattern matching; returns matching file paths.', {
            'pattern': ('pattern', 'string', 'Glob pattern to match', True),
            'path': ('path', 'string', 'Directory to search in', False)}),
        'grep': ('grep', 'Search file contents using a regular expression.', {
            'pattern': ('pattern', 'string', 'The regex pattern', True),
            'path': ('path', 'string', 'Directory to search in', False),
            'include': ('include', 'string', 'File pattern to include, e.g. "*.cpp"', False)}),
        'edit': ('edit', 'Replace oldString with newString in a file. oldString must be unique unless replaceAll is set.', {
            'path': ('filePath', 'string', 'The absolute path to the file', True),
            'old': ('oldString', 'string', 'Text to replace', True), 'new': ('newString', 'string', 'Replacement', True),
            'all': ('replaceAll', 'boolean', 'Replace all occurrences', False)}),
        'write': ('write', 'Write content to a file, creating directories as needed.', {
            'path': ('filePath', 'string', 'The absolute path to the file', True),
            'content': ('content', 'string', 'The content to write', True)}),
        'bash': ('bash', 'Run a command in a shell. Use it for builds, tests and git.', {
            'command': ('command', 'string', 'The command to run', True),
            'description': ('description', 'string', 'Short description of the command', False)}),
        'todo': ('todowrite', 'Update the todo list of this session.', {
            'todos': ('todos', 'array', 'List of {"content", "status"} items', True)}),
    },
}


def tool_schemas(style):
    out = []
    for op, (name, desc, args) in TOOLSETS[style].items():
        props, req = {}, []
        for _, (an, ty, ad, r) in args.items():
            p = {'type': ty, 'description': ad}
            if ty == 'array':
                p['items'] = {'type': 'object', 'properties': {'content': {'type': 'string'},
                                                                'status': {'type': 'string', 'enum': ['pending', 'in_progress', 'completed']}},
                              'required': ['content', 'status']}
            props[an] = p
            if r:
                req.append(an)
        out.append({'type': 'function', 'function': {'name': name, 'description': desc,
                                                     'parameters': {'type': 'object', 'properties': props, 'required': req}}})
    return out


# ================================================================================================ workspace
TEST_RE = re.compile(r'^\s*(?:def test_|async def test_|TEST(?:_F)?\(|#\[test\]|func Test|\[Fact\]|\[Test\]|@Test|'
                     r'(?:it|test)\(\s*[\'"`]|Describe |It \')', re.M)


class Workspace:
    """files: rel -> loader; changes kept in memory; posix or Windows display paths"""

    def __init__(self, root, files, windows=False):
        self.windows = windows
        self.root = root.rstrip('/\\')
        self.files = files
        self.cache, self.changed, self.orig = {}, {}, {}
        self.todos = []

    def disp(self, rel):
        if self.windows:
            return self.root + ('\\' + rel.replace('/', '\\') if rel else '')
        return self.root + ('/' + rel if rel else '')

    def norm(self, p):
        p = str(p or '').strip().strip('"\'').replace('\\', '/')
        r = self.root.replace('\\', '/')
        if p.lower().startswith(r.lower() + '/'):
            p = p[len(r) + 1:]
        elif p.lower() == r.lower() or p in ('.', './', '', '/'):
            return ''
        while p.startswith('./'):
            p = p[2:]
        return p.strip('/')

    def get(self, rel):
        if rel in self.changed:
            return self.changed[rel]
        if rel in self.files:
            if rel not in self.cache:
                self.cache[rel] = self.files[rel]()
            return self.cache[rel]
        return None

    def paths(self):
        return sorted(set(self.files) | set(self.changed))

    def is_dir(self, rel):
        return rel == '' or any(p.startswith(rel + '/') for p in self.paths())

    # ---- tools
    def read(self, path, offset=None, limit=None):
        rel = self.norm(path)
        t = self.get(rel)
        if t is None:
            return f'Error: {path} is a directory' if self.is_dir(rel) else f'Error: file not found: {path}'
        lines = t.split('\n')
        try:
            off = max(1, int(offset or 1))
            lim = max(1, min(400, int(limit or 100)))
        except (TypeError, ValueError):
            off, lim = 1, 100
        out, n = [], 0
        for i in range(off - 1, min(len(lines), off - 1 + lim)):
            s = f'{i + 1:>5}\t{lines[i][:400]}'
            if n + len(s) > 8000:
                break
            out.append(s)
            n += len(s) + 1
        last = off - 1 + len(out)
        if last < len(lines):
            out.append(f'... ({len(lines)} lines in all; continue with offset={last + 1})')
        return '\n'.join(out) if out else f'(file has {len(lines)} lines)'

    def listdir(self, path):
        rel = self.norm(path)
        p = str(path or '').replace('\\', '/').rstrip('/')
        r = self.root.replace('\\', '/')
        if p and r.lower().startswith(p.lower() + '/'):   # a parent of the workspace
            return r.rsplit('/', 1)[-1] + '/'
        if not self.is_dir(rel):
            return f'Error: not a directory: {path}'
        pre = rel + '/' if rel else ''
        ents = set()
        for p in self.paths():
            if p.startswith(pre):
                rest = p[len(pre):]
                ents.add(rest.split('/')[0] + ('/' if '/' in rest else ''))
        ents = sorted(ents, key=lambda e: (not e.endswith('/'), e))
        return '\n'.join(ents[:200]) + (f'\n... ({len(ents)} entries)' if len(ents) > 200 else '') if ents else '(empty)'

    def glob(self, pattern, path=None):
        base = self.norm(path) if path else ''
        pat = str(pattern or '*').replace('\\', '/')
        if pat.lower().startswith(self.root.replace('\\', '/').lower() + '/'):
            pat = self.norm(pat)
        out = []
        for p in self.paths():
            if base and not p.startswith(base + '/'):
                continue
            q = p[len(base) + 1:] if base else p
            if fnmatch.fnmatch(q, pat) or fnmatch.fnmatch(q, pat.replace('**/', '')) or \
                    ('/' not in pat and fnmatch.fnmatch(q.rsplit('/', 1)[-1], pat)):
                out.append(self.disp(p))
        return '\n'.join(out[:100]) + (f'\n... ({len(out)} files)' if len(out) > 100 else '') if out else 'No files found'

    def grep(self, pattern, path=None, include=None):
        try:
            rx = re.compile(str(pattern))
        except re.error:
            rx = re.compile(re.escape(str(pattern)))
        base = self.norm(path) if path else ''
        hits, total = [], 0
        for p in self.paths():
            if base and p != base and not p.startswith(base + '/'):
                continue
            if include and not fnmatch.fnmatch(p.rsplit('/', 1)[-1], str(include)):
                continue
            t = self.get(p) or ''
            for i, line in enumerate(t.split('\n'), 1):
                if rx.search(line):
                    total += 1
                    if len(hits) < 50:
                        hits.append(f'{self.disp(p)}:{i}: {line.strip()[:200]}')
        if not hits:
            return 'No matches found'
        return '\n'.join(hits) + (f'\n... ({total} matches in all)' if total > len(hits) else '')

    def edit(self, path, old, new, replace_all=False):
        rel = self.norm(path)
        t = self.get(rel)
        if t is None:
            return f'Error: file not found: {path}'
        old, new = str(old or ''), str(new or '')
        if not old:
            return 'Error: the text to replace is empty'
        n = t.count(old)
        if n == 0:
            return f'Error: the text to replace was not found in {path}'
        if n > 1 and not replace_all:
            return f'Error: the text to replace occurs {n} times in {path}; add more context or replace all'
        self.orig.setdefault(rel, t)
        self.changed[rel] = t.replace(old, new) if replace_all else t.replace(old, new, 1)
        return f'Edited {path}: {n if replace_all else 1} replacement(s).'

    def write(self, path, content):
        rel = self.norm(path)
        if not rel:
            return 'Error: no file name'
        self.orig.setdefault(rel, self.get(rel))
        self.changed[rel] = str(content or '')
        return f'Wrote {self.changed[rel].count(chr(10)) + 1} lines to {self.disp(rel)}'

    def todo(self, todos):
        if not isinstance(todos, list):
            return 'Error: todos must be a list'
        self.todos = todos
        return '\n'.join(f"[{'x' if isinstance(t, dict) and t.get('status') == 'completed' else ' '}] "
                         f"{t.get('content', '') if isinstance(t, dict) else t}" for t in todos) or '(empty list)'

    def diff(self):
        out = []
        for rel in sorted(self.changed):
            a = (self.orig.get(rel) or '').split('\n')
            b = self.changed[rel].split('\n')
            out += list(difflib.unified_diff(a, b, 'a/' + rel, 'b/' + rel, lineterm='', n=2))
        s = '\n'.join(out)
        return s[:8000] + ('\n... (diff cut)' if len(s) > 8000 else '')

    VERSIONS = [
        (r'^(?:python3?|py(?:\s+-3)?)\s+(?:--version|-V)\b', 'Python 3.12.7'),
        (r'^node\s+(?:-v|--version)\b', 'v22.11.0'), (r'^npm\s+(?:-v|--version)\b', '10.9.0'),
        (r'^dotnet\s+--version\b', '8.0.404'),
        (r'^dotnet\s+--info\b', '.NET SDK:\n Version:           8.0.404\n\nRuntime Environment:\n OS Name:     {os}\n\n.NET runtimes installed:\n  Microsoft.NETCore.App 8.0.11'),
        (r'^go\s+version\b', 'go version go1.22.9 {goos}'), (r'^cargo\s+(?:-V|--version)\b', 'cargo 1.83.0'),
        (r'^rustc\s+(?:-V|--version)\b', 'rustc 1.83.0'), (r'^javac?\s+(?:-version|--version)\b', 'openjdk 21.0.5 2024-10-15'),
        (r'^(?:g\+\+|gcc)\s+--version\b', 'g++ (GCC) 14.2.1'), (r'^clang\+*\s+--version\b', 'clang version 19.1.5'),
        (r'^cmake\s+--version\b', 'cmake version 3.31.2'), (r'^git\s+--version\b', 'git version 2.47.1'),
        (r'^(?:pwsh|powershell)\s+(?:-v|--version)\b|\$psversiontable', 'PowerShell 7.4.6'),
        (r'^tsc\s+(?:-v|--version)\b', 'Version 5.7.2'), (r'^(?:mvn|gradle)\s+(?:-v|--version)\b', 'Apache Maven 3.9.9'),
        (r'^(?:pip3?|python3? -m pip)\s+(?:--version|-V)\b', 'pip 24.3.1'),
    ]

    def bash(self, command, rng):
        """a simulated shell: chained commands (&&, ||, ;), simple pipes (head, tail, grep, wc -l), the file tools,
        version queries, git, builds and tests; anything else succeeds without output"""
        outs = []
        for seg in re.split(r'\s*(?:&&|\|\||;|\n|(?<![&|>])&(?![&>]))\s*', str(command or '')):
            seg = re.sub(r'\s\d?>&\d|\s\d?>\s*\S+|\s\d>>\s*\S+', '', ' ' + seg).strip()
            if not seg:
                continue
            parts = [p.strip() for p in seg.split('|')]
            out = self.one(parts[0], rng)
            for f in parts[1:]:
                m = re.match(r'(?:head|select-object\s+-first)\s*(?:-n\s*)?-?(\d+)', f, re.I)
                if m:
                    out = '\n'.join(out.split('\n')[:int(m.group(1))])
                    continue
                m = re.match(r'(?:tail|select-object\s+-last)\s*(?:-n\s*)?-?(\d+)', f, re.I)
                if m:
                    out = '\n'.join(out.split('\n')[-int(m.group(1)):])
                    continue
                m = re.match(r'(?:grep|findstr|select-string)\s+(?:-\S+\s+)*["\']?([^"\']+?)["\']?$', f, re.I)
                if m:
                    out = '\n'.join(l for l in out.split('\n') if m.group(1).lower() in l.lower())
                    continue
                if re.match(r'wc\s+-l|measure-object', f, re.I):
                    out = str(len(out.split('\n')) if out else 0)
            if out:
                outs.append(out)
        return '\n'.join(outs) if outs else '(exit code 0, no output)'

    def one(self, c, rng):
        low = c.lower()
        osname = 'Windows' if self.windows else 'Linux'
        for rx, v in self.VERSIONS:
            if re.search(rx, c.strip(), re.I):
                return v.format(os=osname, goos='windows/amd64' if self.windows else 'linux/amd64')
        if re.match(r'(cd|set-location|sl|mkdir|md|touch|new-item|rm|del|remove-item|rmdir|mv|move|cp|copy|copy-item|'
                    r'move-item|chmod|export|set|\$env:|source|\.|clear|cls|true|exit)\b', low):
            if re.match(r'(mkdir|md|new-item)\b', low) and 'new-item' in low and '-itemtype file' in low:
                return ''
            return ''
        if re.match(r'(echo|write-output|write-host|printf)\b', low):
            s = re.sub(r'^(echo|write-output|write-host|printf)\s*(-\w+\s+)*', '', c, flags=re.I).strip()
            s = s.strip('"\'').replace('$?', '0').replace('$LASTEXITCODE', '0').replace('\\n', '\n')
            return s
        if re.match(r'(pwd|get-location|gl)\b', low):
            return self.root
        if re.match(r'(which|where|where\.exe|get-command|gcm|command -v|type -p)\b', low):
            prog = c.split()[-1]
            return (f'C:\\Program Files\\{prog}\\{prog}.exe' if self.windows else f'/usr/bin/{prog}')
        if re.match(r'(whoami)\b', low):
            return 'dev'
        if re.match(r'(uname|ver)\b', low):
            return 'Linux 6.8.0 x86_64' if not self.windows else 'Microsoft Windows [Version 10.0.26100]'
        if re.match(r'(date|get-date)\b', low):
            return 'Thu Dec 10 10:00:00 UTC 2026'
        if re.search(r'\bgit\s+status', low):
            if not self.changed:
                return 'On branch main\nnothing to commit, working tree clean'
            mod = [f'\tmodified:   {p}' for p in sorted(self.changed) if self.orig.get(p) is not None]
            new = [f'\t{p}' for p in sorted(self.changed) if self.orig.get(p) is None]
            s = 'On branch main\n'
            if mod:
                s += 'Changes not staged for commit:\n' + '\n'.join(mod) + '\n'
            if new:
                s += 'Untracked files:\n' + '\n'.join(new) + '\n'
            return s
        if re.search(r'\bgit\s+diff', low):
            return self.diff() or ''
        if re.search(r'\bgit\s+log', low):
            return 'commit 3f2a9c1e0b7d4a5f8e6c2b1a0d9e8f7c6b5a4d3e\nAuthor: Workspace <workspace>\nDate:   Mon Dec 7 10:12:44 2026\n\n    Import'
        if re.search(r'\bgit\s+(add|checkout|switch|stash|restore)\b', low):
            return ''
        if re.search(r'\bgit\s+commit\b', low):
            return f'[main 7c41e2a] {(re.findall(r"-m\s+[\"\'](.*?)[\"\']", c) or ["update"])[0]}\n {len(self.changed)} files changed'
        tests = sum(len(TEST_RE.findall(self.changed[p])) for p in self.changed)
        if re.search(r'\b(pytest|unittest|go test|cargo test|npm (run )?test|node --test|dotnet test|ctest|mvn test|'
                     r'gradle test|invoke-pester|vitest|jest|bats)\b', low) or re.search(r'python3? \S*test\S*\.py', low):
            n = tests or rng.randint(3, 9)
            if 'pytest' in low or 'python' in low:
                return f'{"." * n}\n{n} passed in {rng.uniform(0.05, 1.5):.2f}s'
            if 'go test' in low:
                return f'ok  \texample.com/app\t{rng.uniform(0.01, 0.9):.3f}s'
            if 'cargo' in low:
                return f'running {n} tests\n' + ''.join(f'test tests::case_{i} ... ok\n' for i in range(n)) + \
                    f'\ntest result: ok. {n} passed; 0 failed; 0 ignored; finished in {rng.uniform(0.0, 0.3):.2f}s'
            if 'dotnet' in low:
                return f'Passed!  - Failed:     0, Passed:    {n}, Skipped:     0, Total:    {n}, Duration: {rng.randint(20, 900)} ms'
            if 'pester' in low:
                return f'Tests completed in {rng.uniform(0.2, 2):.2f}s\nTests Passed: {n}, Failed: 0, Skipped: 0'
            if 'ctest' in low:
                return f'100% tests passed, 0 tests failed out of {n}'
            return f'# tests {n}\n# pass {n}\n# fail 0'
        if re.search(r'\b(cmake|make|ninja|cargo build|cargo check|cargo clippy|go build|go vet|dotnet build|tsc|npm run build|'
                     r'npm install|npm ci|mvn|gradle|javac|g\+\+|gcc|clang|cl\.exe|py_compile|compileall|ruff|mypy|eslint|'
                     r'pip install|shellcheck|psscriptanalyzer|invoke-scriptanalyzer)\b', low):
            if 'cargo' in low:
                return f'   Compiling app v0.1.0\n    Finished `dev` profile [unoptimized + debuginfo] target(s) in {rng.uniform(0.5, 9):.2f}s'
            if 'dotnet' in low:
                return 'Build succeeded.\n    0 Warning(s)\n    0 Error(s)'
            if 'cmake' in low or 'ninja' in low or re.search(r'\bmake\b', low):
                return '-- Configuring done\n-- Generating done\n[1/3] Building CXX object\n[2/3] Building CXX object\n[3/3] Linking CXX executable app'
            if 'mvn' in low or 'gradle' in low:
                return 'BUILD SUCCESSFUL in 3s'
            if 'npm' in low and ('install' in low or ' ci' in low):
                return f'added {rng.randint(40, 300)} packages in {rng.randint(2, 9)}s'
            if 'pip install' in low:
                return 'Successfully installed the requirements'
            if 'mypy' in low:
                return 'Success: no issues found'
            return ''
        m = re.match(r'(?:cat|type|get-content|gc|more|less|bat)\s+(?:-\S+\s+)*["\']?([^\s"\']+)', c, re.I)
        if m:
            t = self.get(self.norm(m.group(1)))
            return f'{m.group(1)}: No such file or directory' if t is None else t[:8000] + ('\n...' if len(t) > 8000 else '')
        m = re.match(r'(head|tail)\s+(?:-n\s*)?-?(\d+)?\s*["\']?([^\s"\']+)', c, re.I)
        if m:
            t = self.get(self.norm(m.group(3)))
            if t is None:
                return f'{m.group(3)}: No such file or directory'
            n = int(m.group(2) or 10)
            ls = t.split('\n')
            return '\n'.join(ls[:n] if m.group(1).lower() == 'head' else ls[-n:])
        m = re.match(r'wc\s+(?:-\w+\s+)*([^\s]+)', c)
        if m:
            t = self.get(self.norm(m.group(1)))
            return f'{m.group(1)}: No such file or directory' if t is None else f'{t.count(chr(10))} {m.group(1)}'
        m = re.match(r'(ls|dir|get-childitem|gci|tree)\b(.*)', c, re.I)
        if m:
            args = [x.strip('"\'') for x in m.group(2).split() if not x.startswith('-') and not x.startswith('/') or
                    x.startswith('/') and len(x) > 3]
            rec = bool(re.search(r'\s-\w*r|\s-recurse|^tree', low))
            path = args[0] if args else ''
            if rec:
                return self.glob('*', path or None)
            return self.listdir(path)
        m = re.match(r'find\s+(\S+)(.*)', c)
        if m:
            nm = re.search(r'-i?name\s+["\']?([^"\'\s]+)', m.group(2))
            base = m.group(1).strip('"\'')
            return self.glob(nm.group(1) if nm else '*', None if base in ('.', './') else base)
        m = re.match(r'(?:grep|rg|findstr|select-string|ag)\s+((?:-\S+\s+)*)["\']([^"\']+)["\']\s*([^\s]*)', c, re.I) or \
            re.match(r'(?:grep|rg|findstr|select-string|ag)\s+((?:-\S+\s+)*)(\S+)\s*([^\s]*)', c, re.I)
        if m:
            return self.grep(m.group(2), m.group(3).strip('"\'') or None)
        m = re.match(r'du\b.*?([^\s]+)?$', c)
        if m:
            return f'{rng.randint(40, 900)}K\t{m.group(1) or "."}'
        return '(exit code 0, no output)'

    def call(self, style, name, args, rng):
        op = next((k for k, v in TOOLSETS[style].items() if v[0] == name), None)
        if op is None:
            return f'Error: unknown tool {name}'
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                return 'Error: the arguments are not valid JSON'
        if not isinstance(args, dict):
            return 'Error: the arguments must be an object'
        amap = {v[0]: k for k, v in TOOLSETS[style][op][2].items()}
        a = {amap.get(k, k): v for k, v in args.items()}
        for k, (an, _, _, req) in TOOLSETS[style][op][2].items():
            if req and k not in a:
                return f'Error: missing required parameter {an}'
        try:
            if op == 'read':
                return self.read(a['path'], a.get('offset'), a.get('limit'))
            if op == 'list':
                return self.listdir(a['path'])
            if op == 'glob':
                return self.glob(a['pattern'], a.get('path'))
            if op == 'grep':
                return self.grep(a['pattern'], a.get('path'), a.get('include'))
            if op == 'edit':
                return self.edit(a['path'], a['old'], a['new'], bool(a.get('all')))
            if op == 'write':
                return self.write(a['path'], a['content'])
            if op == 'bash':
                return self.bash(a['command'], rng)
            if op == 'todo':
                return self.todo(a['todos'])
        except Exception as e:   # a tool result, never a crash of the generator
            return f'Error: {type(e).__name__}: {e}'
        return 'Error: unsupported'


# ================================================================================================ sources for prompts
class Sources:
    def __init__(self):
        self.lib = C.base_lib()
        self.py = C.stdlib_files(self.lib)
        self.nib_code, self.nib_docs = C.nibbler_files()
        self._text = {}

    def stdlib(self, rel):
        if ('s', rel) not in self._text:
            self._text[('s', rel)] = C.read_stdlib(rel, self.lib).replace('\r\n', '\n')
        return self._text[('s', rel)]

    def nibbler(self, rel):
        if ('n', rel) not in self._text:
            self._text[('n', rel)] = C.read_nibbler(rel)
        return self._text[('n', rel)]


def py_defs(src):
    """(name, first line, last line, is_class) of the functions and classes of a Python source (ast, not run)"""
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.end_lineno:
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            out.append((node.name, first, node.end_lineno, isinstance(node, ast.ClassDef)))
    return out


CPP_HEAD = re.compile(r'^(?!\s)(?!(?:if|for|while|switch|return|namespace|struct|class|enum|union|typedef|using|#)\b)'
                      r'[\w:<>,\s\*&\[\]]*?\b([A-Za-z_]\w*)\s*\([^;{}]*\)\s*(?:const\s*)?(?:noexcept\s*)?(?:->\s*[\w:<>]+\s*)?\{\s*$')


def cpp_defs(src):
    """(name, first, last) of functions written as 'head ... {' at column 0 and closed by '}' at column 0"""
    lines = src.split('\n')
    out = []
    for i, line in enumerate(lines):
        m = CPP_HEAD.match(line)
        if not m:
            continue
        for j in range(i + 1, min(len(lines), i + 400)):
            if lines[j].startswith('}'):
                out.append((m.group(1), i + 1, j + 1))
                break
    return out


def snippet(src_kind, srcs, rng):
    """(language, file label, code) of a function or class of 12..150 lines"""
    for _ in range(50):
        if src_kind == 'stdlib':
            rel = rng.choice(srcs.py)
            t = srcs.stdlib(rel)
            defs = [d for d in py_defs(t) if 12 <= d[2] - d[1] + 1 <= 150]
            lang, label = 'Python', 'Lib/' + rel
        else:
            rel = rng.choice([r for r in srcs.nib_code if r.endswith(('.cpp', '.cu', '.h', '.cuh', '.py'))])
            t = srcs.nibbler(rel)
            if rel.endswith('.py'):
                defs = [d for d in py_defs(t) if 12 <= d[2] - d[1] + 1 <= 150]
                lang = 'Python'
            else:
                defs = [d for d in cpp_defs(t) if 12 <= d[2] - d[1] + 1 <= 150]
                lang = 'CUDA C++' if rel.endswith(('.cu', '.cuh')) else 'C++'
            label = rel
        if defs:
            d = rng.choice(defs)
            code = '\n'.join(t.split('\n')[d[1] - 1:d[2]])
            if len(code) <= 9000:
                return lang, label, code
    raise RuntimeError('no snippet found')


# ================================================================================================ agents
AGENT_SYSTEMS = [
    "You are a software engineering agent. You work in the project at {root} on a {os} machine through the tools you "
    "are given. Read and search the code before you change it, make the smallest change that does the job, and run the "
    "build or the tests when the project has them. When you are done, reply with a short summary of what you found or "
    "changed. Answer in the language the user writes in.\n\nWorking directory: {root}\nPlatform: {os}\nDate: 2026-12-10",
    "You are an expert programmer helping a user with their codebase. Use the tools to look at the code; never guess what "
    "a file contains. Prefer editing existing files to creating new ones. Keep explanations brief and concrete and cite "
    "code as path:line.\n\n<env>\ncwd: {root}\nos: {os}\nshell: {shell}\n</env>",
    "You are a coding assistant with access to a workspace at {root}. Plan what you need to know, use the tools to find "
    "it, and report back concisely. Do not invent output of commands you did not run.",
    "You are an autonomous coding agent. The user gives you a task in the repository at {root}. Work through it with the "
    "tools until it is done or you are blocked, then explain the result in a few sentences. Use the todo tool for tasks "
    "with several steps if you have one.\n\nEnvironment: {os}, {shell}. The repository is a git checkout.",
]
PYLIB_PACKAGES = ['json', 'email', 'http', 'logging', 'asyncio', 'concurrent', 'importlib', 'urllib', 'xml', 'sqlite3',
                  'unittest', 'tomllib', 'zipfile', 'wsgiref', 'xmlrpc', 'html', 'dbm', 'collections', 'pathlib', 're',
                  'zoneinfo', 'multiprocessing', 'curses', 'sysconfig', 'venv', 'encodings', 'tkinter', 'idlelib']
PYLIB_GROUPS = {
    'textkit': ['textwrap.py', 'string.py', 'shlex.py', 'difflib.py'],
    'datakit': ['csv.py', 'configparser.py', 'statistics.py', 'fractions.py'],
    'fsutil': ['shutil.py', 'glob.py', 'fnmatch.py', 'tempfile.py', 'filecmp.py'],
    'functional': ['functools.py', 'operator.py', 'heapq.py', 'bisect.py', 'contextlib.py'],
    'cli': ['argparse.py', 'getopt.py', 'optparse.py', 'cmd.py'],
    'netkit': ['ipaddress.py', 'socketserver.py', 'smtplib.py', 'ftplib.py'],
    'timekit': ['calendar.py', '_pydatetime.py', '_strptime.py'],
    'typekit': ['dataclasses.py', 'enum.py', 'abc.py', 'copy.py', 'types.py'],
    'codetools': ['inspect.py', 'dis.py', 'ast.py', 'tokenize.py'],
    'archive': ['tarfile.py', 'gzip.py', 'bz2.py', 'lzma.py'],
    'mailtools': ['mailbox.py', 'imaplib.py', 'poplib.py', 'mimetypes.py'],
    'webtools': ['webbrowser.py', 'http/server.py', 'http/cookies.py'],
}
PY_TASKS_EN = [
    'Where is `{func}` defined in this project and what does it do? Give a short explanation with file and line references.',
    'Add type hints to `{func}` in {file} without changing its behaviour.',
    'Write unittest tests for `{func}` from {file} in a new file tests/test_{stem}.py, then run them.',
    'Give me an overview of this project: the main modules, the public API and how the pieces fit together.',
    'Find every place that calls `{func}` and summarise how it is used.',
    'Refactor `{func}` in {file}: split it into smaller helpers without changing behaviour, then check that nothing else breaks.',
    'Add a docstring to each public function in {file} that does not have one.',
    'Someone reported that `{func}` misbehaves on empty input. Read the code, decide whether that can happen, and fix it if it can.',
    'Port `{func}` from {file} to {lang} as a standalone file port/{stem}.{ext}.',
    'Is there dead code in {file}? Look for private helpers that are never used and list them; do not delete anything.',
    'Explain the error handling in {file}: which exceptions can escape its public functions, and where are they raised?',
    'Rename the local variables in `{func}` to clearer names and add comments where the logic is not obvious.',
    'What is the time complexity of `{func}`? Look at the code and explain.',
    'Add debug logging with the logging module to `{func}` at the important decision points.',
    'I want to understand `{cls}`. Read it and explain its responsibilities and its most important methods.',
    'Compare {file} and {file2}: what does each module do, and how do they depend on each other?',
]
PY_TASKS_DE = [
    'Wo ist `{func}` definiert und was macht die Funktion? Erkläre es kurz mit Datei- und Zeilenangaben.',
    'Schreibe Tests für `{func}` aus {file} in eine neue Datei tests/test_{stem}.py und führe sie aus.',
    'Gib mir einen Überblick über dieses Projekt: die wichtigsten Module und wie sie zusammenhängen.',
    'Füge `{func}` in {file} Typannotationen hinzu, ohne das Verhalten zu ändern.',
    'Erkläre mir die Klasse `{cls}`: Wofür ist sie da und welche Methoden sind am wichtigsten?',
]
PY_TASKS_ZH = [
    '`{func}` 定义在哪里？它做什么？请结合文件和行号简要说明。',
    '为 {file} 中的 `{func}` 编写单元测试，放到新文件 tests/test_{stem}.py 中，然后运行测试。',
    '请概述这个项目：主要模块、公共 API 以及它们之间的关系。',
    '给 {file} 中的 `{func}` 添加类型注解，不要改变它的行为。',
    '请阅读 `{cls}` 类，解释它的职责和最重要的方法。',
]
NIB_TASKS_EN = [
    'What does `{func}` in {file} do, and where is it called from?',
    'Find where the environment variable {env} is read and describe what it controls.',
    'Summarise the section "{heading}" of {md} in a few sentences, and point to the code it describes.',
    'Review {file} for possible bugs or unclear code. Report what you find; do not change anything.',
    'Explain the build setup of this repository: how are components and targets defined, and how would I add a new test program?',
    'Add a short comment above `{func}` in {file} that says why it exists (read enough of the code to be sure).',
    'Which tests cover {file}? Look through tests/ and tell me.',
    'Write a Python script tools/{tool}.py that {tooltask}. Use only the standard library.',
    'How does the server handle {topic}? Find the relevant code and explain it.',
    'Give me a map of the src/ folder: one line per component saying what it is for.',
    'Find all CUDA kernels in {file} and explain what each one computes.',
]
NIB_TASKS_DE = [
    'Was macht `{func}` in {file}, und von wo wird es aufgerufen?',
    'Finde heraus, wo die Umgebungsvariable {env} gelesen wird, und erkläre, was sie steuert.',
    'Fasse den Abschnitt "{heading}" aus {md} kurz zusammen.',
]
NIB_TASKS_ZH = [
    '{file} 中的 `{func}` 做什么？它在哪里被调用？',
    '找到环境变量 {env} 在哪里被读取，并说明它控制什么。',
    '总结 {md} 中 "{heading}" 这一节的内容。',
]
NIB_TOOLS = [('loc_per_component', 'counts the lines of code per component folder under src/ and prints a sorted table'),
             ('env_vars', 'lists every NIBBLER_ environment variable with the files that read it'),
             ('big_functions', 'prints the 20 longest functions in src/ by line count'),
             ('header_check', 'checks that every source file under src/ starts with a comment and lists those that do not'),
             ('todo_list', 'collects TODO and FIXME comments from the code with file and line'),
             ('readme_index', 'prints the headings of every README.md as an indented table of contents')]
NIB_TOPICS = ['tool calls in the model output', 'the reasoning_effort field of a request', 'streamed responses',
              'the /slots endpoint', 'API keys', 'stop strings', 'requests that arrive while all slots are busy',
              'the Anthropic Messages API', 'the context length limit']
NEW_LANGS = {'C++': ('CMake', 'cpp'), 'C#': ('.NET 8', 'cs'), 'TypeScript': ('Node 22', 'ts'), 'JavaScript': ('Node 22', 'js'),
             'Python': ('Python 3.12', 'py'), 'Rust': ('cargo', 'rs'), 'Go': ('Go modules', 'go'), 'Java': ('Gradle', 'java'),
             'PowerShell': ('a PowerShell 7 module', 'ps1'), 'Bash': ('bash', 'sh')}
NEW_PROJECTS = ['counts words, lines and bytes in files like wc', 'converts CSV files to JSON',
                'renames files by a pattern with a preview mode', 'checks the links in a Markdown file',
                'finds duplicate files by SHA-256 hash', 'is a to-do list stored in a JSON file',
                'parses and validates semantic versions', 'is a tiny key-value store with a write-ahead log',
                'formats durations and byte sizes for humans', 'solves sudoku puzzles read from a text file',
                'follows a log file and highlights errors', 'generates passwords with configurable rules',
                'converts between units of length, mass and temperature', 'finds the shortest path through a maze read from a file',
                'checks a list of HTTP endpoints for health with timeouts', 'computes statistics (mean, median, percentiles) of numbers in a file']
PROJ_NAMES = ['wordcount', 'csv2json', 'renamer', 'linkcheck', 'dupfinder', 'todo', 'semver', 'kvstore', 'humanize',
              'sudoku', 'logtail', 'passgen', 'units', 'mazepath', 'healthcheck', 'numstats']
NEW_TASKS = [
    'Create a small {lang} command-line tool in this empty folder that {proj}. Add a README with build and run instructions, then build it.',
    'Set up a {lang} project here ({tool}) for a program that {proj}, with unit tests, and run the tests.',
    'Start a {lang} library in this folder that {proj}; write the main source file and one test file, then run the tests.',
]
NEW_TASKS_DE = ['Lege in diesem leeren Ordner ein kleines {lang}-Kommandozeilenprogramm an, das {proj_de}. Schreibe auch eine README und baue es.']
NEW_TASKS_ZH = ['在这个空文件夹中用 {lang} 创建一个小型命令行程序，功能是：{proj_zh}。写一个 README，然后构建它。']
PROJ_DE = ['Wörter, Zeilen und Bytes in Dateien zählt', 'CSV-Dateien in JSON umwandelt', 'doppelte Dateien per SHA-256 findet',
           'eine To-do-Liste in einer JSON-Datei verwaltet', 'Passwörter nach Regeln erzeugt']
PROJ_ZH = ['统计文件中的单词数、行数和字节数', '把 CSV 文件转换成 JSON', '通过 SHA-256 查找重复文件', '管理保存在 JSON 文件中的待办事项',
           '按规则生成密码']


def pick_lang(rng, langs=None):
    names = langs or list(LANGS)
    return rng.choices(names, [LANGS[n][2] for n in names])[0]


def effort_for(cat, rng):
    if cat == 'think':
        return 'high'
    p_high = {'code': 0.35, 'snippet': 0.3, 'prose': 0.3, 'de': 0.3, 'zh': 0.3, 'agent': 0.4}[cat]
    x = rng.random()
    return 'high' if x < p_high else 'low' if x < p_high + 0.07 else 'off'


def pylib_workspace(srcs, rng):
    """(name, {path in the workspace: stdlib file}): a package (at most 40 of its files) or a group of modules"""
    if rng.random() < 0.6:
        pkg = rng.choice([p for p in PYLIB_PACKAGES if any(r.startswith(p + '/') for r in srcs.py)])
        rels = [r for r in srcs.py if r.startswith(pkg + '/')]
        if len(rels) > 40:
            rels = sorted(rng.sample(rels, 40))
        return pkg, {r: r for r in rels}
    name, rels = rng.choice(sorted(PYLIB_GROUPS.items()))
    return name, {r.rsplit('/', 1)[-1]: r for r in rels if r in srcs.py}


def make_agent_job(kind, srcs, rng, lang_ui):
    windows = rng.random() < 0.3
    style = rng.choice(['snake', 'caps', 'lower'])
    if kind == 'pylib':
        name, fmap = pylib_workspace(srcs, rng)
        root = ('C:\\work\\' if windows else '/work/') + name
        rel = rng.choice(sorted(fmap))
        defs = py_defs(srcs.stdlib(fmap[rel]))
        fn = [d for d in defs if not d[3]]
        cl = [d for d in defs if d[3]]
        func = rng.choice(fn)[0] if fn else 'main'
        cls = rng.choice(cl)[0] if cl else func
        rel2 = rng.choice(sorted(fmap))
        tl = {'en': PY_TASKS_EN, 'de': PY_TASKS_DE, 'zh': PY_TASKS_ZH}[lang_ui]
        t = rng.choice(tl)
        plang = pick_lang(rng, ['C++', 'C#', 'TypeScript', 'Rust', 'Go', 'Java'])
        ext = {'C++': 'cpp', 'C#': 'cs', 'TypeScript': 'ts', 'Rust': 'rs', 'Go': 'go', 'Java': 'java'}[plang]
        task = t.format(func=func, cls=cls, file=rel, file2=rel2, stem=rel.rsplit('/', 1)[-1][:-3].lstrip('_'),
                        lang=plang, ext=ext)
        ws_name = 'python-stdlib:' + name
    elif kind == 'nibbler':
        fmap = None
        root = 'C:\\src\\nibbler' if windows else '/work/nibbler'
        code = [r for r in srcs.nib_code if r.endswith(('.cpp', '.cu', '.h', '.cuh', '.py'))]
        for _ in range(20):
            rel = rng.choice(code)
            defs = cpp_defs(srcs.nibbler(rel)) if not rel.endswith('.py') else [(d[0], d[1], d[2]) for d in py_defs(srcs.nibbler(rel))]
            if defs:
                break
        func = rng.choice(defs)[0] if defs else 'main'
        envs = sorted({m for r in srcs.nib_code for m in re.findall(r'NIBBLER_[A-Z0-9_]+', srcs.nibbler(r))})
        md = rng.choice(srcs.nib_docs)
        heads = re.findall(r'^#{2,3} (.+)$', srcs.nibbler(md), re.M) or ['Overview']
        tool, tooltask = rng.choice(NIB_TOOLS)
        tl = {'en': NIB_TASKS_EN, 'de': NIB_TASKS_DE, 'zh': NIB_TASKS_ZH}[lang_ui]
        t = rng.choice(tl)
        if 'CUDA kernels' in t:
            rel = rng.choice([r for r in code if r.endswith('.cu')])
        task = t.format(func=func, file=rel, env=rng.choice(envs) if envs else 'NIBBLER_TRACE', md=md,
                        heading=rng.choice(heads).strip(), tool=tool, tooltask=tooltask, topic=rng.choice(NIB_TOPICS))
        ws_name = 'nibbler'
    else:   # an empty project
        plang = rng.choice(list(NEW_LANGS))
        if lang_ui in ('de', 'zh'):
            k = rng.randrange(len(PROJ_DE))
            name = ['wordcount', 'csv2json', 'dupfinder', 'todo', 'passgen'][k]
            task = NEW_TASKS_DE[0].format(lang=plang, proj_de=PROJ_DE[k]) if lang_ui == 'de' else \
                NEW_TASKS_ZH[0].format(lang=plang, proj_zh=PROJ_ZH[k])
        else:
            k = rng.randrange(len(NEW_PROJECTS))
            name = PROJ_NAMES[k]
            task = rng.choice(NEW_TASKS).format(lang=plang, proj=NEW_PROJECTS[k], tool=NEW_LANGS[plang][0])
        root = ('C:\\work\\' if windows else '/work/') + name
        fmap = {}
        ws_name = 'empty:' + plang
    osname = 'Windows 11' if windows else 'Linux'
    shell = 'PowerShell 7' if windows else 'bash'
    system = rng.choice(AGENT_SYSTEMS).format(root=root, os=osname, shell=shell)
    if style == 'snake':   # this style has no todo tool
        system = system.replace(' Use the todo tool for tasks with several steps if you have one.', '')
    return {'style': style, 'root': root, 'windows': windows, 'files_kind': kind, 'workspace': ws_name, 'map': fmap,
            'messages': [{'role': 'system', 'content': system}, {'role': 'user', 'content': task}]}


def build_jobs(srcs, counts, seed=SEED):
    rng = random.Random(seed)
    jobs = []

    def add(cat, messages, lang='en', tools_style=None, agent=None, effort=None, max_tokens=None):
        e = effort or effort_for(cat, rng)
        if cat == 'agent':   # an agent step may write a whole file
            mt = 4096 if e in ('high', 'xhigh') else 3072
        else:
            mt = max_tokens or (2560 if e in ('high', 'xhigh') else rng.choice([1536, 2048]))
        jobs.append({'category': cat, 'messages': messages, 'lang': lang, 'tools_style': tools_style, 'agent': agent,
                     'effort': e, 'max_tokens': mt,
                     'sampling': {} if rng.random() < 0.5 else {'temperature': 0.7}})

    def maybe_tools(msgs):
        """a quarter of the plain requests carry tools, as agent clients send them (empty scratch workspace)"""
        if rng.random() < 0.25:
            st = rng.choice(['snake', 'caps', 'lower'])
            sys_ = rng.choice(AGENT_SYSTEMS).format(root='/work/scratch', os='Linux', shell='bash')
            return [{'role': 'system', 'content': sys_}] + msgs, st
        if rng.random() < 0.2:
            return [{'role': 'system', 'content': rng.choice(
                ['You are a helpful assistant.', 'You are a senior software engineer. Be precise and concise.',
                 'You are a friendly tutor. Explain things clearly.', 'Answer briefly and accurately.'])}] + msgs, None
        return msgs, None

    for _ in range(counts['code']):
        x = rng.random()
        if x < 0.70:
            L = pick_lang(rng)
            t = rng.choice(GEN_TASKS)
            T = LANGS[L][1]
            ex = rng.choice(CODE_EXTRAS).format(T=T)
            ex2 = rng.choice(CODE_EXTRAS).format(T=T) if rng.random() < 0.3 else ''
            p = rng.choice(CODE_FORMS).format(L=LANGS[L][0], t=t)
            p = ' '.join(s for s in (p, ex, ex2 if ex2 != ex else '') if s)
        elif x < 0.80:
            L, p = 'SQL', rng.choice(SQL_TASKS)
        elif x < 0.90:
            L = 'PowerShell'
            p = f'Write a PowerShell 7 {rng.choice(PS_TASKS)}. ' + rng.choice(['Add comment-based help.', 'Use approved verbs.', '', 'Explain it briefly.'])
        else:
            L = 'Bash'
            p = f'Write {rng.choice(SH_TASKS)} in bash. ' + rng.choice(['Make it robust (set -euo pipefail).', '', 'Explain the tricky parts.'])
        msgs, st = maybe_tools([{'role': 'user', 'content': p.strip()}])
        add('code', msgs, tools_style=st)
        jobs[-1]['code_lang'] = L
    for _ in range(counts['snippet']):
        lang_, label, code = snippet('stdlib' if rng.random() < 0.55 else 'nibbler', srcs, rng)
        t, kind = rng.choice(SNIPPET_TASKS)
        if kind == 'py' and lang_ != 'Python':
            t = 'Add doc comments to this code. Return the complete code.'
        L = pick_lang(rng, [x for x in LANGS if x != lang_.replace('CUDA ', '')])
        t = t.format(L=LANGS[L][0], T=LANGS.get(lang_.replace('CUDA ', ''), LANGS['Python'])[1])
        ui = 'en'
        if rng.random() < 0.15:
            t, ui = rng.choice(SNIPPET_ZH_DE)
        fence = {'Python': 'python', 'C++': 'cpp', 'CUDA C++': 'cuda'}[lang_]
        p = f'From {label}:\n\n```{fence}\n{code}\n```\n\n{t}' if rng.random() < 0.5 else f'{t}\n\n```{fence}\n{code}\n```'
        msgs, st = maybe_tools([{'role': 'user', 'content': p}])
        add('snippet', msgs, lang=ui, tools_style=st)
    for i in range(counts['think']):
        if rng.random() < 0.8:
            p = rng.choice(THINK_TASKS).format(L=LANGS[pick_lang(rng)][0])
        else:
            p = rng.choice(THINK_PLAIN)
        msgs, st = maybe_tools([{'role': 'user', 'content': p}])
        add('think', msgs, tools_style=st, effort='xhigh' if i % 10 == 9 else 'high', max_tokens=3072)
    for cat, pool, n in (('prose', PROSE_TASKS, counts['prose']), ('de', DE_TASKS, counts['de']), ('zh', ZH_TASKS, counts['zh'])):
        order = []
        while len(order) < n:
            o = list(range(len(pool)))
            rng.shuffle(o)
            order += o
        for k in order[:n]:
            msgs, st = maybe_tools([{'role': 'user', 'content': pool[k]}])
            add(cat, msgs, lang={'prose': 'en'}.get(cat, cat), tools_style=st)
    for _ in range(counts['agent']):
        x = rng.random()
        kind = 'pylib' if x < 0.4 else 'nibbler' if x < 0.75 else 'empty'
        y = rng.random()
        ui = 'de' if y < 0.1 else 'zh' if y < 0.2 else 'en'
        ag = make_agent_job(kind, srcs, rng, ui)
        add('agent', ag.pop('messages'), lang=ui, tools_style=ag['style'], agent=ag)
    rng.shuffle(jobs)
    for i, j in enumerate(jobs):
        j['id'] = f'g{i:04d}'
        j['seed'] = 1000 + 16 * i
    return jobs


NUDGE = {'en': "That's enough exploring for now. Please stop calling tools and give me your answer based on what you "
              "have found so far.",
         'de': 'Das reicht an Recherche. Bitte rufe keine Tools mehr auf und antworte jetzt mit dem, was du bisher '
               'herausgefunden hast.',
         'zh': '先到这里吧。请不要再调用工具了，根据目前找到的信息直接给出你的回答。'}


# ================================================================================================ client
def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body, ensure_ascii=False).encode('utf-8'), {'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'HTTP {e.code}: {e.read()[:300]!r}') from None


def workspace_for(job, srcs):
    ag = job.get('agent')
    if not ag:
        return Workspace('/work/scratch', {}, False)
    if ag['files_kind'] == 'nibbler':
        files = {r: (lambda r=r: srcs.nibbler(r)) for r in srcs.nib_code + srcs.nib_docs}
    else:
        files = {k: (lambda r=r: srcs.stdlib(r)) for k, r in ag['map'].items()}
    return Workspace(ag['root'], files, ag['windows'])


def run_job(job, url, srcs, steps_max):
    rng = random.Random(job['seed'])
    ws = workspace_for(job, srcs)
    style = job['tools_style']
    tools = tool_schemas(style) if style else None
    msgs = [dict(m) for m in job['messages']]
    steps_cap = steps_max if job.get('agent') else 4
    nudged = False
    usage = {'prompt_tokens': 0, 'completion_tokens': 0, 'cached_tokens': 0}
    t0, finish, steps = time.time(), None, 0
    while True:
        body = {'messages': msgs, 'max_tokens': job['max_tokens'], 'reasoning_effort': job['effort'],
                'seed': job['seed'] + steps, 'stream': False, **job['sampling']}
        if tools:
            body['tools'] = tools
        r = post(url + '/v1/chat/completions', body)
        ch = r['choices'][0]
        m, finish = ch['message'], ch.get('finish_reason')
        u = r.get('usage') or {}
        usage['prompt_tokens'] += u.get('prompt_tokens', 0)
        usage['completion_tokens'] += u.get('completion_tokens', 0)
        usage['cached_tokens'] += (u.get('prompt_tokens_details') or {}).get('cached_tokens', 0) or 0
        am = {'role': 'assistant', 'content': m.get('content') or ''}
        if m.get('reasoning_content'):
            am['reasoning_content'] = m['reasoning_content']
        calls = [c for c in (m.get('tool_calls') or []) if c.get('function', {}).get('name')]
        if calls:
            am['tool_calls'] = [{'id': c.get('id') or f'call_{steps}_{k}', 'type': 'function',
                                 'function': {'name': c['function']['name'], 'arguments': c['function'].get('arguments') or '{}'}}
                                for k, c in enumerate(calls)]
        msgs.append(am)
        steps += 1
        if not calls or finish == 'length' or nudged:
            break
        for c in am['tool_calls']:
            out = ws.call(style, c['function']['name'], c['function']['arguments'], rng)
            msgs.append({'role': 'tool', 'tool_call_id': c['id'], 'content': out})
        if steps >= steps_cap:   # as a user who interrupts: one more request for the answer, then the end
            msgs.append({'role': 'user', 'content': NUDGE[job['lang']]})
            nudged = True
    tb = {'messages': msgs, 'reasoning_effort': job['effort']}
    if tools:
        tb['tools'] = tools
    rt = post(url + '/apply-template', tb, timeout=120)
    text = rt['prompt']
    gp = '<|im_start|>assistant\n<think>' + ('</think>' if job['effort'] == 'off' else '')
    if not text.endswith(gp):
        raise RuntimeError('rendered prompt does not end with the generation prompt')
    text = text[:-len(gp)]
    ntok = len(post(url + '/tokenize', {'content': text, 'parse_special': True}, timeout=120)['tokens'])
    return {'messages': msgs, 'tools': tools, 'steps': steps, 'nudged': nudged, 'finish': finish, 'usage': usage, 'text': text,
            'text_tokens': ntok, 'seconds': round(time.time() - t0, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='')
    ap.add_argument('--url', default='http://127.0.0.1:8087')
    ap.add_argument('--jobs', type=int, default=8)
    ap.add_argument('--steps', type=int, default=8, help='agent requests before the user asks for the answer')
    ap.add_argument('--counts', default='code=210,snippet=65,think=60,prose=75,de=70,zh=75,agent=45')
    ap.add_argument('--first', type=int, default=0, help='only the first N jobs (a pilot)')
    ap.add_argument('--only', default='', help='only these categories')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--seed', type=int, default=SEED)
    a = ap.parse_args()
    counts = {k: int(v) for k, v in (x.split('=') for x in a.counts.split(','))}
    srcs = Sources()
    jobs = build_jobs(srcs, counts, a.seed)
    if a.list:
        from collections import Counter as Cn
        print(len(jobs), 'jobs')
        print(' categories', dict(Cn(j['category'] for j in jobs)))
        print(' efforts', dict(Cn(j['effort'] for j in jobs)))
        print(' languages', dict(Cn(j['lang'] for j in jobs)))
        print(' with tools', sum(1 for j in jobs if j['tools_style']))
        print(' code languages', dict(Cn(j.get('code_lang') for j in jobs if j['category'] == 'code')))
        print(' agent workspaces', dict(Cn(j['agent']['workspace'].split(':')[0] for j in jobs if j.get('agent'))))
        return
    if a.only:
        jobs = [j for j in jobs if j['category'] in a.only.split(',')]
    if a.first:
        jobs = jobs[:a.first]
    done = set()
    if os.path.exists(a.out):
        done = {json.loads(l)['id'] for l in open(a.out, encoding='utf-8') if l.strip()}
    todo = [j for j in jobs if j['id'] not in done]
    print(f'{len(jobs)} jobs, {len(done)} done before, {len(todo)} to run, {a.jobs} at once', flush=True)
    lock = threading.Lock()
    t0 = time.time()
    stats = {'n': 0, 'tok': 0, 'err': 0}
    meta = {'server': 'Nibbler (dense_w4 off)', 'model': 'Qwen4-35B-A3B NVFP4', 'date': '2026-12-10',
            'tool': 'Nibbler tools/w4cal/generate.py', 'seed': a.seed, 'counts': counts, 'agent_steps': a.steps}

    def work(j):
        try:
            res = run_job(j, a.url, srcs, a.steps)
        except Exception as e:
            with lock:
                stats['err'] += 1
                print(f"ERROR {j['id']} {j['category']}: {e}", flush=True)
            return
        rec = {k: v for k, v in j.items() if k not in ('messages', 'agent')}
        if j.get('agent'):
            rec['workspace'] = j['agent']['workspace']
        rec.update(res)
        rec['meta'] = meta
        with lock:
            with open(a.out, 'a', encoding='utf-8') as f:
                f.write(json.dumps(rec, ensure_ascii=False) + '\n')
            stats['n'] += 1
            stats['tok'] += res['usage']['completion_tokens']
            el = time.time() - t0
            print(f"[{stats['n']}/{len(todo)}] {j['id']} {j['category']:7s} {j['effort']:5s} steps {res['steps']} "
                  f"gen {res['usage']['completion_tokens']:5d} text {res['text_tokens']:6d} {res['seconds']:6.1f} s | "
                  f"total {stats['tok']} tok in {el:.0f} s = {stats['tok'] / max(el, 1):.0f} tok/s", flush=True)

    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
        list(ex.map(work, todo))
    print(f"done: {stats['n']} jobs, {stats['err']} errors, {stats['tok']} tokens written in {time.time() - t0:.0f} s", flush=True)


if __name__ == '__main__':
    main()
