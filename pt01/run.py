import json
import os
from random import shuffle

import urllib3
import io
import re
import collections
import random
import math
import pickle
import json

from datetime import datetime


class Word:
    def __init__(self, word):
        self.word = word
        self.neighbours = []
        self.neighbour_counters = []
        self.neighbour_probabilities = None

    def check_neighbour(self, neighbour_word):
        if neighbour_word not in self.neighbours:
            self.neighbours.append(neighbour_word)
            self.neighbour_counters.append(1)
        else:
            self.neighbour_counters[self.neighbours.index(neighbour_word)] += 1

    def calculate_probabilities(self):
        self.neighbour_probabilities = [0, ] * len(self.neighbours)

        main_sum = sum(self.neighbour_counters)

        for i in range(len(self.neighbours)):
            self.neighbour_probabilities[i] = self.neighbour_counters[i]/main_sum


class Model:
    def __init__(self, alpha):
        self.words = {}
        self.words_list = []
        self.alpha = alpha

    def fit(self, words):
        fit_time = datetime.now()
        for i in range(0, len(words)-1):

            first_word = words[i]
            second_word = words[i+1]

            if first_word not in self.words.keys():
                self.words[first_word] = Word(first_word)

            self.words[first_word].check_neighbour(second_word)

        self.words_list = list(self.words.keys())

        print(f"model.fit() is done --- {datetime.now() - fit_time}")

    def prob(self, v, w):
        if v not in self.words.keys():
            return (0 + self.alpha) / (0 + self.alpha * len(self.words.keys()))
        if w in self.words[v].neighbours:
            return (self.words[v].neighbour_counters[self.words[v].neighbours.index(w)] + self.alpha) /\
                   (sum(self.words[v].neighbour_counters) + self.alpha * len(self.words.keys()))
        else:
            return (0 + self.alpha) / (0 + self.alpha * len(self.words.keys()))

    def generate(self, start_word, T, seed=42):
        probs = []
        for next_word in self.words_list:
            probs.append(self.prob(v=start_word, w=next_word) ** (1/T))

        main_sum = sum(probs)
        for i in range(len(probs)):
            probs[i] = probs[i] / main_sum

        if seed is not None:
            random.seed(seed)
        return random.choices(population=self.words_list, weights=probs)[0]

    def logprob(self, words):

        words.append('%%')
        s = 0
        new_pare_counter = 0

        for i in range(0, len(words)-1):
            prob = self.prob(v=words[i], w=words[i+1])

            if prob == (0 + self.alpha) / (0 + self.alpha * len(self.words.keys())):
                new_pare_counter += 1

            prob = math.log(prob)
            s += prob
        return s, new_pare_counter


def list_to_string(a):
    result = []
    for i in a:
        result += list(i)
    return result


def merge_combination(symbols, a, b):
    result = []
    combination = list(a) + list(b)
    n = 2

    i = 0

    while i < len(symbols):
        #print(list_to_string(symbols[i:i + n]), combination)
        if list_to_string(symbols[i:i + n]) == combination:
            result.append(''.join(combination))
            i += n
        else:
            result.append(symbols[i])
            i += 1

    return result


def tokenize_word(word, tokens):
    text = word + "</w>"
    tokens = sorted(set(tokens), key=len, reverse=True)

    result = []
    pos = 0

    while pos < len(text):
        match = next(
            (token for token in tokens if text.startswith(token, pos)),
            None
        )

        result.append(match)
        pos += len(match)

    return result


def save_bpe(merges, initial_vocab, chars, words, tokens_bpe, example_words, filename="bpe.json"):

    example_dict = {}
    for word in example_words:
        example_dict[word] = tokenize_word(word=word, tokens=tokens_bpe)

    stats = {
        "chars": len(chars),
        "words": len(words),
        "tokens_bpe": len(tokens_bpe),
        "tokens_per_word": len(tokens_bpe) / len(words),
        "compression_vs_chars": len(chars) / len(tokens_bpe),
    }

    data = {
        "vocab_size": len(initial_vocab) + len(merges),
        "num_merges": len(merges),
        "merges": [list(pair) for pair in merges],
        "examples": example_dict,
        "stats": stats,
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def save_bigram(corpus, words, train_words, val_words, top20,
                generations, likelihood, perplexity,  filename="bigram.json"):

    data = {
        "corpus": corpus,
        "words": len(words),
        "train_words": len(train_words),
        "val_words": len(val_words),
        "vocab_size": len(val_words),
        "top20": top20,
        "perplexity": perplexity,
        "likelihood": likelihood,
        "generation": generations,
    }

    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def list2str(arr):
    result = ""
    for word in arr:
        result += word + " "
    result = result.strip()
    return result


if __name__ == "__main__":

    target_url = "https://raw.githubusercontent.com/nevmenandr/word2vec-russian-novels/master/books_before/WarAndPeace.txt"
    target_filename = "corpus.txt"

    if not os.path.isfile(target_filename):

        http = urllib3.PoolManager()
        response = http.request("GET", target_url)
        text = response.data.decode("utf-8")

        with open(target_filename, "w", encoding="utf-8") as f:
            f.write(text)

    ''' --- 1 --- '''
    f = io.open(target_filename, mode="r", encoding="utf-8")
    main_text = f.read()

    main_text = main_text.lower()

    main_text = main_text.replace("ё", "е")

    main_words = re.findall(r"[а-я]+(?:-[а-я]+)*", main_text, flags=re.IGNORECASE)

    train_words = main_words[0:int(len(main_words)*0.9)]
    test_words = main_words[int(len(main_words)*0.9):len(main_words)]

    words_count = len(main_words)
    main_dict = collections.Counter(main_words)
    unic_words_count = len(main_dict.keys())

    '''print(f"Words count: {words_count}")
    print(f"Unique words count: {unic_words_count}")
    print("Top 20 words:")'''
    top_20 = collections.Counter(main_dict).most_common(20)
    '''for word, count in top_20:
        print(word, "\t-\t", count)'''

    ''' --- 2 --- '''
    train_dict = collections.Counter(train_words)

    model = Model(alpha=0.01)
    model.fit(words=train_words)

    ''' --- 3 --- '''
    generations = []
    start_words = ["князь", "она"]
    temperatures = [0.5, 1, 2]

    for start_word in start_words:
        for temperature in temperatures:

            string = [start_word]

            for _ in range(30):
                print(string[-1], end=' ')
                string.append(model.generate(start_word=string[-1], T=temperature, seed=42))

            generations.append({"temperature":temperature, "start": start_word, "text": list2str(string)})
            print()

    print("\n", string)

    ''' --- 4 --- '''
    likelihood = {}

    clear_sentence = test_words[0:12]
    shuffle_sentence = test_words[0:12]
    random.shuffle(shuffle_sentence)

    logprob_sentence, unseen_pairs_in_sentence = model.logprob(clear_sentence)
    logprob_shuffled, _ = model.logprob(shuffle_sentence)

    likelihood["sentence"] = list2str(clear_sentence)
    likelihood["shuffled"] = list2str(shuffle_sentence)
    likelihood["alpha"] = 0.01
    likelihood["logprob_sentence"] = logprob_sentence
    likelihood["logprob_shuffled"] = logprob_shuffled
    likelihood["unseen_pairs_in_sentence"] = unseen_pairs_in_sentence

    ''' --- 5 --- '''

    alphas = [1, 0.1, 0.01]
    perplexity = {}

    for a in alphas:
        model = Model(alpha=a)
        model.fit(words=train_words)

        current_perplexity, _ = model.logprob(words=test_words)
        current_perplexity = math.exp(-current_perplexity / len(test_words)-1)
        perplexity[a] = current_perplexity

    '''save_bigram(corpus=target_url,
                words=main_words,
                train_words=train_words,
                val_words=test_words,
                top20=top_20,
                generations=generations,
                likelihood=likelihood,
                perplexity=perplexity,
                filename="artifacts/bigram.json")'''

    ''' --- 6 --- '''
    symbols = []
    for i, word in enumerate(main_words):
        symbols.extend(list(word))

        if i < len(main_words) - 1:
            symbols.append("</w>")

    started_symbols = symbols.copy()

    merges = []

    for iteration in range(20):

        count_dict = {}

        for symbol in range(0, len(symbols)-1):
            if symbols[symbol] == "</w>":
                continue
            if f"{symbols[symbol]} {symbols[symbol+1]}" in count_dict.keys():
                count_dict[f"{symbols[symbol]} {symbols[symbol+1]}"] += 1
            else:
                count_dict[f"{symbols[symbol]} {symbols[symbol+1]}"] = 1

        # print(count_dict)
        sorted_symbols = sorted(count_dict.items(), key=lambda item: item[1], reverse=True)
        a, b = sorted_symbols[0][0].split(' ')
        print(a, b)
        merges.append((a, b))
        #print(sorted_symbols)
        # print(len(symbols))
        symbols = merge_combination(symbols=symbols, a=a, b=b)
        # print(len(symbols))

    print(merges)
    print(len(merges))

    '''save_bpe(merges=merges,
             initial_vocab=set(started_symbols),
             chars=started_symbols,
             words=main_words,
             tokens_bpe=symbols,
             example_words=["наполеон", "андрей", "сказала", "неудовольствие", "лошадь"],
             filename="artifacts/bpe.json")'''

    print(tokenize_word(word='наполенон', tokens=symbols))
    print(tokenize_word(word='неудовольствие', tokens=symbols))
