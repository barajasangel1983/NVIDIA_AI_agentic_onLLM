import threading

from langchain_core.runnables import RunnableLambda
from tqdm.auto import tqdm


def batch_process(fn, inputs: list, max_concurrency: int = 20):
    """Run `fn` (or a Runnable) over `inputs` concurrently with a progress bar.

    Useful for metadata generation, embeddings, classification, or any other
    per-document LLM call that doesn't depend on the others.
    """
    lock = threading.Lock()
    pbar = tqdm(total=len(inputs))

    def process_doc(value):
        try:
            output = fn(value)
        except Exception as e:
            print(f"Exception in thread: {e}")
            output = None
        with lock:
            pbar.update(1)
        return output

    try:
        lc_runnable = fn if hasattr(fn, "batch") else RunnableLambda(process_doc)
        return lc_runnable.batch(inputs, config={"max_concurrency": max_concurrency})
    finally:
        pbar.close()
