import json
import random
from word_lists import ENGLISH_WORDS, CHINESE_WORDS, SPANISH_WORDS, FRENCH_WORDS

random.seed(42)

# ---------------------------------------------------------------------------
# Tokenizer configuration
# ---------------------------------------------------------------------------
TOKENIZER_SPECS = {
    "llama31": "unsloth/Llama-3.1-8B-Instruct",   # community mirror (same tokenizer)
    "qwen25":  "Qwen/Qwen2.5-7B-Instruct",
    "gemma2":  "unsloth/gemma-2-9b-it",            # community mirror (same tokenizer)
}


def _load_tokenizers():
    """Load real HuggingFace tokenizers (download-once, cached afterwards).

    Returns a dict  {short_name: tokenizer}  or *None* values for any
    tokenizer that could not be loaded (so the generator can fall back
    to the legacy ratio-based approximation for that model).
    """
    from transformers import AutoTokenizer

    tokenizers = {}
    for short_name, model_id in TOKENIZER_SPECS.items():
        try:
            tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
            tokenizers[short_name] = tok
            print(f"  [OK]   {short_name:8s} <- {model_id}  (vocab {tok.vocab_size:,})")
        except Exception as exc:
            print(f"  [WARN] {short_name:8s} <- {model_id}  FAILED: {exc}")
            tokenizers[short_name] = None
    return tokenizers


class BenchmarkGenerator:
    def __init__(self):
        self.dataset = []
        self.sample_id = 1

        print("Loading real tokenizers …")
        self.tokenizers = _load_tokenizers()
        n_ok = sum(1 for v in self.tokenizers.values() if v is not None)
        print(f"  {n_ok}/{len(self.tokenizers)} tokenizers loaded successfully.\n")

    # ------------------------------------------------------------------
    def count_char_in_word(self, word, char, case_sensitive=True):
        """Count occurrences of a character in a word."""
        if not case_sensitive:
            word = word.lower()
            char = char.lower()
        return word.count(char)

    def get_word_frequency_zipf(self, word, lang_code):
        """Return Zipf word frequency from `wordfreq` (log-scale).

        Note: This method intentionally consumes one `random.uniform(1.0, 5.0)`
        draw to keep the generator's global RNG stream identical to the legacy
        implementation (so the generated *samples* stay stable across versions).
        """
        legacy_draw = random.uniform(1.0, 5.0)  # preserve RNG stream compatibility
        try:
            from wordfreq import zipf_frequency
            return float(zipf_frequency(word, lang_code))
        except Exception as exc:
            raise RuntimeError(
                "wordfreq.zipf_frequency failed; aborting to avoid random placeholder values. "
                f"(word={word!r}, lang_code={lang_code!r}, legacy_draw={legacy_draw:.4f})"
            ) from exc

    def tokenize_word(self, word):
        """Return real token counts using loaded tokenizers.

        For any tokenizer that failed to load, falls back to a simple
        chars-per-token ratio estimate so the pipeline never breaks.
        """
        results = {}
        for short_name, tok in self.tokenizers.items():
            key = f"{short_name}_tokens"
            if tok is not None:
                # encode without special tokens to get pure word-level count
                ids = tok.encode(word, add_special_tokens=False)
                results[key] = len(ids)
            else:
                # fallback: approximate ratio
                results[key] = max(1, round(len(word) / 3.5))
        return results
    
    def get_difficulty(self, word_length, char_count, task_type):
        """Determine difficulty level based on word properties.
        
        Updated thresholds to accommodate 5-20 character word range.
        """
        if task_type in ["simple_repeated"]:
            # For 5-20 character words
            if word_length <= 8 and char_count <= 2:
                return "easy"
            elif word_length <= 14 and char_count <= 4:
                return "medium"
            else:
                return "hard"
        elif task_type in ["complex_multi_char", "complex_unique_count"]:
            if word_length <= 8:
                return "easy"
            elif word_length <= 14:
                return "medium"
            else:
                return "hard"
        elif task_type.startswith("multi_language"):
            if word_length <= 6:
                return "easy"
            elif word_length <= 10:
                return "medium"
            else:
                return "hard"
        else:  # varying_positions, case_sensitivity
            if word_length <= 8:
                return "easy"
            elif word_length <= 14:
                return "medium"
            else:
                return "hard"
    
    def generate_simple_repeated(self, num_samples=1500):
        """Task 1: Simple repeated character counting.
        
        As per paper: word length range 5-20 characters.
        Stratified sampling across 16 length bins (5-20).
        """
        # 16 length bins (5-20), aim for approximately equal distribution
        samples_per_length = num_samples // 16  # ~93 samples per length bin
        remaining = num_samples - (samples_per_length * 16)
        
        for length_bin in range(5, 21):  # 5-20 characters as per paper
            # Get words of this length
            words_of_length = [w for w in ENGLISH_WORDS if len(w) == length_bin]
            
            if not words_of_length:
                # If no words of exact length, use closest available
                words_of_length = [w for w in ENGLISH_WORDS if abs(len(w) - length_bin) <= 2]
            
            target_count = samples_per_length
            # Distribute remaining samples across the first (remainder) bins
            if remaining > 0:
                target_count += 1
                remaining -= 1
            
            generated = 0
            max_attempts = target_count * 10
            attempts = 0
            
            while generated < target_count and attempts < max_attempts:
                attempts += 1
                
                if not words_of_length:
                    break
                    
                word = random.choice(words_of_length)
                
                # Select a character that appears 1-5 times
                char_counts = {}
                for char in set(word.lower()):
                    count = word.lower().count(char)
                    if 1 <= count <= 5:
                        char_counts[char] = count
                
                if not char_counts:
                    continue
                
                target_char = random.choice(list(char_counts.keys()))
                answer = char_counts[target_char]
                
                tokenization = self.tokenize_word(word)
                difficulty = self.get_difficulty(len(word), answer, "simple_repeated")
                
                sample = {
                    "id": self.sample_id,
                    "task_type": "simple_repeated",
                    "word": word,
                    "target_char": target_char,
                    "question": f"How many times does the character '{target_char}' appear in the word '{word}'?",
                    "answer": answer,
                    "word_length": len(word),
                    "word_frequency": self.get_word_frequency_zipf(word, "en"),  # Zipf (log-scale)
                    "llama31_tokens": tokenization["llama31_tokens"],
                    "qwen25_tokens": tokenization["qwen25_tokens"],
                    "gemma2_tokens": tokenization["gemma2_tokens"],
                    "difficulty_level": difficulty
                }
                
                self.dataset.append(sample)
                self.sample_id += 1
                generated += 1
    
    def generate_complex_multi_char(self, num_samples=1500):
        """Task 2: Complex multi-character counting.
        
        Word length: 6-18 characters for more variation.
        """
        # Subtask 2a: Multiple target characters (750 samples)
        for _ in range(num_samples // 2):
            word = random.choice([w for w in ENGLISH_WORDS if 6 <= len(w) <= 18])
            
            # Select 2-3 target characters
            unique_chars = list(set(word.lower()))
            if len(unique_chars) < 2:
                continue
            
            num_targets = random.randint(2, min(3, len(unique_chars)))
            target_chars = random.sample(unique_chars, num_targets)
            
            answer = sum(word.lower().count(char) for char in target_chars)
            
            tokenization = self.tokenize_word(word)
            difficulty = self.get_difficulty(len(word), answer, "complex_multi_char")
            
            sample = {
                "id": self.sample_id,
                "task_type": "complex_multi_char",
                "word": word,
                "target_char": ",".join(target_chars),
                "question": f"How many times do the characters {target_chars} appear in total in the word '{word}'?",
                "answer": answer,
                "word_length": len(word),
                "word_frequency": self.get_word_frequency_zipf(word, "en"),
                "llama31_tokens": tokenization["llama31_tokens"],
                "qwen25_tokens": tokenization["qwen25_tokens"],
                "gemma2_tokens": tokenization["gemma2_tokens"],
                "difficulty_level": difficulty
            }
            
            self.dataset.append(sample)
            self.sample_id += 1
        
        # Subtask 2b: Unique character counting (750 samples)
        for _ in range(num_samples // 2):
            word = random.choice([w for w in ENGLISH_WORDS if 6 <= len(w) <= 18])
            
            answer = len(set(word.lower()))
            
            tokenization = self.tokenize_word(word)
            difficulty = self.get_difficulty(len(word), answer, "complex_unique_count")
            
            sample = {
                "id": self.sample_id,
                "task_type": "complex_unique_count",
                "word": word,
                "target_char": "unique",
                "question": f"How many unique characters are in the word '{word}'?",
                "answer": answer,
                "word_length": len(word),
                "word_frequency": self.get_word_frequency_zipf(word, "en"),
                "llama31_tokens": tokenization["llama31_tokens"],
                "qwen25_tokens": tokenization["qwen25_tokens"],
                "gemma2_tokens": tokenization["gemma2_tokens"],
                "difficulty_level": difficulty
            }
            
            self.dataset.append(sample)
            self.sample_id += 1
    
    def generate_multi_language(self, num_samples=1000):
        """Task 3: Multi-language character counting."""
        language_distribution = {
            "english": (ENGLISH_WORDS, 400),
            "chinese": (CHINESE_WORDS, 300),
            "spanish": (SPANISH_WORDS, 150),
            "french": (FRENCH_WORDS, 150)
        }
        
        for lang, (word_list, count) in language_distribution.items():
            for _ in range(count):
                word = random.choice(word_list)
                lang_code = {"english": "en", "chinese": "zh", "spanish": "es", "french": "fr"}[lang]
                
                # For Chinese, use character-based counting
                if lang == "chinese":
                    target_char = random.choice(list(word))
                else:
                    unique_chars = list(set(word.lower()))
                    if not unique_chars:
                        continue
                    target_char = random.choice(unique_chars)
                
                answer = word.count(target_char) if lang == "chinese" else word.lower().count(target_char)
                
                tokenization = self.tokenize_word(word)
                difficulty = self.get_difficulty(len(word), answer, f"multi_language_{lang}")
                
                sample = {
                    "id": self.sample_id,
                    "task_type": f"multi_language_{lang}",
                    "word": word,
                    "target_char": target_char,
                    "question": f"How many times does the character '{target_char}' appear in the word '{word}'?",
                    "answer": answer,
                    "word_length": len(word),
                    "word_frequency": self.get_word_frequency_zipf(word, lang_code),
                    "llama31_tokens": tokenization["llama31_tokens"],
                    "qwen25_tokens": tokenization["qwen25_tokens"],
                    "gemma2_tokens": tokenization["gemma2_tokens"],
                    "difficulty_level": difficulty
                }
                
                self.dataset.append(sample)
                self.sample_id += 1
    
    def generate_varying_positions(self, num_samples=500):
        """Task 4: Varying positions character counting.
        
        Word length: 6-18 characters.
        """
        # Subtask 4a: Positional counting (250 samples)
        for _ in range(num_samples // 2):
            word = random.choice([w for w in ENGLISH_WORDS if 6 <= len(w) <= 18])
            
            # Count characters in first/last half
            position_type = random.choice(["first_half", "last_half"])
            mid_point = len(word) // 2
            
            if position_type == "first_half":
                target_section = word[:mid_point]
                question_text = f"How many characters are in the first half of the word '{word}'?"
                answer = len(target_section)
            else:
                target_section = word[mid_point:]
                question_text = f"How many characters are in the last half of the word '{word}'?"
                answer = len(target_section)
            
            tokenization = self.tokenize_word(word)
            difficulty = self.get_difficulty(len(word), answer, "varying_positions_positional")
            
            sample = {
                "id": self.sample_id,
                "task_type": "varying_positions_positional",
                "word": word,
                "target_char": position_type,
                "question": question_text,
                "answer": answer,
                "word_length": len(word),
                "word_frequency": self.get_word_frequency_zipf(word, "en"),
                "llama31_tokens": tokenization["llama31_tokens"],
                "qwen25_tokens": tokenization["qwen25_tokens"],
                "gemma2_tokens": tokenization["gemma2_tokens"],
                "difficulty_level": difficulty
            }
            
            self.dataset.append(sample)
            self.sample_id += 1
        
        # Subtask 4b: Before/after specific character (250 samples with retry logic)
        generated_count = 0
        max_attempts = 1000  # Prevent infinite loop
        attempts = 0
        
        while generated_count < num_samples // 2 and attempts < max_attempts:
            attempts += 1
            word = random.choice([w for w in ENGLISH_WORDS if 6 <= len(w) <= 18])
            
            # Find a character that appears in the word
            unique_chars = list(set(word.lower()))
            if not unique_chars:
                continue
            
            pivot_char = random.choice(unique_chars)
            pivot_index = word.lower().find(pivot_char)
            
            if pivot_index == -1:
                continue
            
            # Count characters before or after the pivot
            position_type = random.choice(["before", "after"])
            
            if position_type == "before":
                target_section = word[:pivot_index]
                if len(target_section) == 0:
                    continue
                question_text = f"How many characters appear before the first '{pivot_char}' in the word '{word}'?"
                answer = len(target_section)
            else:
                target_section = word[pivot_index + 1:]
                if len(target_section) == 0:
                    continue
                question_text = f"How many characters appear after the first '{pivot_char}' in the word '{word}'?"
                answer = len(target_section)
            
            tokenization = self.tokenize_word(word)
            difficulty = self.get_difficulty(len(word), answer, "varying_positions_relative")
            
            sample = {
                "id": self.sample_id,
                "task_type": "varying_positions_relative",
                "word": word,
                "target_char": f"{position_type}_{pivot_char}",
                "question": question_text,
                "answer": answer,
                "word_length": len(word),
                "word_frequency": self.get_word_frequency_zipf(word, "en"),
                "llama31_tokens": tokenization["llama31_tokens"],
                "qwen25_tokens": tokenization["qwen25_tokens"],
                "gemma2_tokens": tokenization["gemma2_tokens"],
                "difficulty_level": difficulty
            }
            
            self.dataset.append(sample)
            self.sample_id += 1
            generated_count += 1
    
    def generate_case_sensitivity(self, num_samples=500):
        """Task 5: Case sensitivity character counting.
        
        Word length: 5-18 characters.
        """
        for _ in range(num_samples):
            word = random.choice([w for w in ENGLISH_WORDS if 5 <= len(w) <= 18])
            
            # Create mixed-case version
            mixed_word = ''.join(
                char.upper() if random.random() > 0.5 else char.lower()
                for char in word
            )
            
            # Select a character that appears in both cases
            unique_chars = list(set(word.lower()))
            if not unique_chars:
                continue
            
            target_char = random.choice(unique_chars)
            
            # Count case-sensitive occurrences
            answer_lower = mixed_word.count(target_char.lower())
            answer_upper = mixed_word.count(target_char.upper())
            answer_total = answer_lower + answer_upper
            
            case_type = random.choice(["lowercase", "uppercase", "total"])
            
            if case_type == "lowercase":
                answer = answer_lower
                question_text = f"How many lowercase '{target_char.lower()}' characters are in '{mixed_word}'?"
            elif case_type == "uppercase":
                answer = answer_upper
                question_text = f"How many uppercase '{target_char.upper()}' characters are in '{mixed_word}'?"
            else:
                answer = answer_total
                question_text = f"How many '{target_char}' characters (case-insensitive) are in '{mixed_word}'?"
            
            tokenization = self.tokenize_word(mixed_word)
            difficulty = self.get_difficulty(len(mixed_word), answer, "case_sensitivity")
            
            sample = {
                "id": self.sample_id,
                "task_type": "case_sensitivity",
                "word": mixed_word,
                "target_char": f"{target_char}_{case_type}",
                "question": question_text,
                "answer": answer,
                "word_length": len(mixed_word),
                "word_frequency": self.get_word_frequency_zipf(mixed_word, "en"),
                "llama31_tokens": tokenization["llama31_tokens"],
                "qwen25_tokens": tokenization["qwen25_tokens"],
                "gemma2_tokens": tokenization["gemma2_tokens"],
                "difficulty_level": difficulty
            }
            
            self.dataset.append(sample)
            self.sample_id += 1
    
    def fill_remaining_samples(self, target_total=5000):
        """Fill remaining samples to reach target total."""
        remaining = target_total - len(self.dataset)
        if remaining <= 0:
            return
        
        print(f"Filling {remaining} remaining samples to reach {target_total}...")
        
        # Fill with simple repeated character counting (most common task)
        available_words = [w for w in ENGLISH_WORDS if 5 <= len(w) <= 15]
        
        for _ in range(remaining):
            word = random.choice(available_words)
            
            char_counts = {}
            for char in set(word.lower()):
                count = word.lower().count(char)
                if 1 <= count <= 5:
                    char_counts[char] = count
            
            if not char_counts:
                # Fallback to any character
                char_counts = {char: word.lower().count(char) for char in set(word.lower())}
            
            target_char = random.choice(list(char_counts.keys()))
            answer = char_counts[target_char]
            
            tokenization = self.tokenize_word(word)
            difficulty = self.get_difficulty(len(word), answer, "simple_repeated")
            
            sample = {
                "id": self.sample_id,
                "task_type": "simple_repeated",
                "word": word,
                "target_char": target_char,
                "question": f"How many times does the character '{target_char}' appear in the word '{word}'?",
                "answer": answer,
                "word_length": len(word),
                "word_frequency": self.get_word_frequency_zipf(word, "en"),
                "llama31_tokens": tokenization["llama31_tokens"],
                "qwen25_tokens": tokenization["qwen25_tokens"],
                "gemma2_tokens": tokenization["gemma2_tokens"],
                "difficulty_level": difficulty
            }
            
            self.dataset.append(sample)
            self.sample_id += 1

    def generate_dataset(self):
        """Generate complete benchmark dataset."""
        print("Generating Task 1: Simple Repeated Character Counting (1,500 samples)...")
        self.generate_simple_repeated(1500)
        
        print("Generating Task 2: Complex Multi-Character Counting (1,500 samples)...")
        self.generate_complex_multi_char(1500)
        
        print("Generating Task 3: Multi-Language Character Counting (1,000 samples)...")
        self.generate_multi_language(1000)
        
        print("Generating Task 4: Varying Positions (500 samples)...")
        self.generate_varying_positions(500)
        
        print("Generating Task 5: Case Sensitivity (500 samples)...")
        self.generate_case_sensitivity(500)
        
        # Fill remaining samples to reach exactly 5000
        self.fill_remaining_samples(5000)
        
        print(f"\nTotal samples generated: {len(self.dataset)}")
        
        return self.dataset
    
    def save_dataset(self, filename="../code_run/benchmark_dataset.json"):
        """Save dataset to JSON file."""
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(self.dataset, f, ensure_ascii=False, indent=2)
        print(f"Dataset saved to {filename}")

if __name__ == "__main__":
    generator = BenchmarkGenerator()
    dataset = generator.generate_dataset()
    generator.save_dataset()
    
    print(f"\nFinal dataset size: {len(dataset)} samples")
    print(f"Sample IDs range: {dataset[0]['id']} to {dataset[-1]['id']}")
