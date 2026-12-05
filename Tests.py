
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier


URL = "http://127.0.0.1:8080/completion"

BASE_PROMPT = "Explain parallel computing in simple terms."

PROMPT_LEVELS = {
    "P1": 1,
    "P2": 8,
    "P3": 24,
    "P4": 48
}

NUM_REQUESTS = 4
NUM_REPETITIONS = 3
N_PREDICT = 96

def send_request(prompt, barrier):

    
    barrier.wait()

    start = time.perf_counter()

    payload = {
        "prompt": prompt,
        "n_predict": N_PREDICT,
        "temperature": 0,
        "cache_prompt": False,
        "stream": False
    }

    req = urllib.request.Request(
        URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    with urllib.request.urlopen(req, timeout=300) as response:
        result = json.loads(response.read().decode("utf-8"))

    elapsed = time.perf_counter() - start

    return {
        "latency": elapsed,
        "timings": result["timings"]
    }




for level, repetitions in PROMPT_LEVELS.items():

    prompt = (BASE_PROMPT + " ") * repetitions

    print(f"\n {level} : {repetitions} répétitions ")

    for repeat in range(1, NUM_REPETITIONS + 1):

        barrier = Barrier(NUM_REQUESTS)

        group_start = time.perf_counter()

        with ThreadPoolExecutor(max_workers=NUM_REQUESTS) as executor:

            futures = [
                executor.submit(send_request, prompt, barrier)
                for _ in range(NUM_REQUESTS)
            ]

            results = [future.result() for future in futures]

        wall_time = time.perf_counter() - group_start

        # Nombre total de tokens générés
        total_generated = sum(
            r["timings"]["predicted_n"] for r in results
        )

        # Débit global du groupe
        throughput = total_generated / wall_time

       

        print(f"\nRépétition {repeat}")

        print(f"Temps total du groupe : {wall_time:.3f} s")
        print(f"Tokens générés : {total_generated}")
        print(f"Débit global génération : {throughput:.2f} tok/s")

        for i, result in enumerate(results, 1):

            timings = result["timings"]

            print(
                f"\nRequête {i}: "
                f"prompt_n={timings.get('prompt_n', 'N/A')} | "
                f"prompt_ms={timings.get('prompt_ms', 'N/A')} | "
                f"prompt tok/s={timings.get('prompt_per_second', 0):.2f} | "
                f"génération tok/s={timings.get('predicted_per_second', 0):.2f} | "
                f"latence={result['latency']:.3f}s"
            )

print("\n")
