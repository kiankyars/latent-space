/**
 * Minimal GPT-2 BPE tokenizer for the browser.
 * Uses pre-exported vocab and merges from the model export step.
 */

interface TokenizerData {
  vocab: Record<string, number>;
  merges: string[];
  added_tokens?: Record<string, number>;
}

export class Tokenizer {
  private encoder: Map<string, number> = new Map();
  private decoder: Map<number, string> = new Map();
  private bpeRanks: Map<string, number> = new Map();
  private cache: Map<string, string[]> = new Map();
  private pat = /'s|'t|'re|'ve|'m|'ll|'d| ?\w+| ?\d+| ?[^\s\w\d]+|\s+/g;

  async load(url: string) {
    const resp = await fetch(url);
    const data: TokenizerData = await resp.json();

    for (const [token, id] of Object.entries(data.vocab)) {
      this.encoder.set(token, id);
      this.decoder.set(id, token);
    }

    for (let i = 0; i < data.merges.length; i++) {
      this.bpeRanks.set(data.merges[i], i);
    }
  }

  encode(text: string): number[] {
    const ids: number[] = [];
    const matches = text.match(this.pat) || [];

    for (const word of matches) {
      const bytes = Array.from(new TextEncoder().encode(word));
      const tokens = bytes.map(b => byteToUnicode(b));
      const bpeTokens = this.bpe(tokens);

      for (const tok of bpeTokens) {
        const id = this.encoder.get(tok);
        if (id !== undefined) ids.push(id);
      }
    }

    return ids;
  }

  decode(ids: number[]): string[] {
    return ids.map(id => {
      const tok = this.decoder.get(id) || `[${id}]`;
      // Convert BPE representation back to readable text
      return unicodeToString(tok);
    });
  }

  private bpe(tokens: string[]): string[] {
    const word = [...tokens];
    if (word.length <= 1) return word;

    const key = word.join(' ');
    if (this.cache.has(key)) return this.cache.get(key)!;

    let pairs = getPairs(word);

    while (true) {
      let minRank = Infinity;
      let bestPair: [string, string] | null = null;

      for (const [a, b] of pairs) {
        const rank = this.bpeRanks.get(`${a} ${b}`);
        if (rank !== undefined && rank < minRank) {
          minRank = rank;
          bestPair = [a, b];
        }
      }

      if (!bestPair) break;

      const [first, second] = bestPair;
      const newWord: string[] = [];
      let i = 0;

      while (i < word.length) {
        const j = word.indexOf(first, i);
        if (j === -1) {
          newWord.push(...word.slice(i));
          break;
        }
        newWord.push(...word.slice(i, j));
        if (j < word.length - 1 && word[j + 1] === second) {
          newWord.push(first + second);
          i = j + 2;
        } else {
          newWord.push(word[j]);
          i = j + 1;
        }
      }

      word.length = 0;
      word.push(...newWord);
      if (word.length === 1) break;
      pairs = getPairs(word);
    }

    this.cache.set(key, word);
    return word;
  }
}

function getPairs(word: string[]): [string, string][] {
  const pairs: [string, string][] = [];
  for (let i = 0; i < word.length - 1; i++) {
    pairs.push([word[i], word[i + 1]]);
  }
  return pairs;
}

// GPT-2 byte-to-unicode mapping
const BYTE_TO_UNICODE: Record<number, string> = {};
const UNICODE_TO_BYTE: Record<string, number> = {};

(function buildByteMap() {
  const bs: number[] = [];
  const cs: number[] = [];
  // printable ASCII
  for (let b = 33; b <= 126; b++) { bs.push(b); cs.push(b); }
  for (let b = 161; b <= 172; b++) { bs.push(b); cs.push(b); }
  for (let b = 174; b <= 255; b++) { bs.push(b); cs.push(b); }
  let n = 0;
  for (let b = 0; b < 256; b++) {
    if (!bs.includes(b)) {
      bs.push(b);
      cs.push(256 + n);
      n++;
    }
  }
  for (let i = 0; i < bs.length; i++) {
    BYTE_TO_UNICODE[bs[i]] = String.fromCharCode(cs[i]);
    UNICODE_TO_BYTE[String.fromCharCode(cs[i])] = bs[i];
  }
})();

function byteToUnicode(b: number): string {
  return BYTE_TO_UNICODE[b] || String.fromCharCode(b);
}

function unicodeToString(s: string): string {
  const bytes: number[] = [];
  for (const ch of s) {
    const b = UNICODE_TO_BYTE[ch];
    bytes.push(b !== undefined ? b : ch.charCodeAt(0));
  }
  return new TextDecoder().decode(new Uint8Array(bytes));
}
