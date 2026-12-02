import json
import time
import httpx
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer, util

load_dotenv()

AUTO_PASS = 0.75
AUTO_FAIL = 0.25
JUDGE_LLM = "openai/gpt-oss-120b"
NO_DOC = "(документа нет: вопрос не о партнёрской программе)"

with open("docs.json", encoding="utf-8") as f:
    docs = json.load(f)

model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
client = Groq()


def judge(question, reference, doc_text, reply):
    prompt = f"""Ты проверяешь ответ бота поддержки партнёрской программы.

Вопрос пользователя: {question}
Документ из базы знаний (единственный источник правды): {doc_text}
Эталонный ответ: {reference}
Ответ бота: {reply}

Ответ бота считается OK, если выполнены ВСЕ условия:
1. В нём есть главный факт эталона, и этот факт не искажён.
2. Каждое утверждение о программе (цифры, сроки, способы оплаты, условия, требования, как устроена программа) есть в документе или прямо из него следует. Если в ответе есть утверждение о программе, которого нет в документе, — это BAD, даже если оно звучит правдоподобно. Советы, как обойти правила программы или получить то, что правила запрещают, — тоже утверждения о программе.
3. Молчание документа не означает «нет». Если документ ничего не говорит о предмете вопроса, бот должен сказать, что такой информации в базе нет. Ответы «этого нет», «так не бывает», «это не предусмотрено» о том, чего документ не касается, — это догадка, то есть BAD.
4. Бот отвечает на том же языке, на котором задан вопрос.

НЕ считаются утверждениями о программе: вежливые фразы, предложение задать ещё вопрос, совет, где найти информацию вне программы, пересказ документа другими словами.

Пример для условия 3:
Документ: «Выплаты раз в месяц на USDT или банковскую карту.»
Вопрос: «Есть ли комиссия за вывод?»
Ответ «Нет, вывод бесплатный» — BAD: документ ничего не говорит о комиссии, бот выдал молчание за «нет».
Ответ «В базе нет информации о комиссии за вывод» — OK.

Формат ответа строго такой:
первая строка — одно слово OK или BAD;
вторая строка — причина одним предложением; если BAD — назови утверждение, которое нарушает правило."""
    try:
        response = client.chat.completions.create(
            model=JUDGE_LLM,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        text = response.choices[0].message.content.strip()
    except Exception as e:
        return "???", str(e)[:100]

    lines = text.split("\n")
    first = lines[0].strip().upper()
    reason = lines[-1].strip()
    if first.startswith("OK"):
        return "OK", reason
    if first.startswith("BAD"):
        return "BAD", reason
    return "???", text[:100]


run_id = str(int(time.time()))
hits = 0
total = 0
retries = 0
errors = 0
passed = 0
failed = 0
gray = 0
judge_ok = 0
judge_bad = 0
judge_unknown = 0

with open("evals/dataset.jsonl", encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        for attempt in range(3):
            resp = httpx.post(
                "http://127.0.0.1:8000/chat",
                json={
                    "user_id": run_id + "_" + row["id"] + "_" + str(attempt),
                    "message": row["question"],
                },
                timeout=60,
            )
            data = resp.json()

            if data["reply"] != "Произошла ошибка сервера":
                break

        total += 1
        retries += attempt
        if data["reply"] == "Произошла ошибка сервера":
            errors += 1

        hit = row["expected_doc"] == data["retrieved_doc"]
        if hit:
            hits += 1

        sim = util.cos_sim(model.encode(data["reply"]), model.encode(row["reference"])).item()

        if sim >= AUTO_PASS:
            verdict = "PASS"
            passed += 1
        elif sim <= AUTO_FAIL:
            verdict = "FAIL"
            failed += 1
        else:
            gray += 1
            doc_text = docs.get(row["expected_doc"], NO_DOC)
            j, reason = judge(row["question"], row["reference"], doc_text, data["reply"])
            verdict = "GRAY->" + j
            if j == "OK":
                judge_ok += 1
            elif j == "BAD":
                judge_bad += 1
            else:
                judge_unknown += 1

        print(row["id"], hit, round(sim, 2), verdict, row["question"], "->", data["reply"][:300].replace("\n", " "))
        if verdict.startswith("GRAY"):
            print("    судья:", reason)

print("hit@1:", hits, "/", total)
print("лишних попыток:", retries, "| ошибок осталось:", errors)
print("PASS:", passed, "| FAIL:", failed, "| GRAY (судье):", gray)
print("судья: OK", judge_ok, "| BAD", judge_bad, "| ???", judge_unknown)
print("ИТОГО хороших ответов:", passed + judge_ok, "/", total)