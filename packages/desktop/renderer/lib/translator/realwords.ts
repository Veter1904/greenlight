/**
 * Real words: tells a short text from a speck of the picture that was read as letters ("anil", "erm", "dic"). The text reader finds letters in a
 * rail, a leaf or a piece of an icon now and then, and is rather sure of them; but the word it reads is one that no language has.
 * Only English: the list (public/translator/words-en.txt) is loaded when the translator starts, and without it nothing is held back.
 */
let words: Set<string> | null = null
let loading = false

// Words of games that are not common English
const GAME_WORDS = ['ammo', 'armour', 'boss', 'combo', 'coop', 'dlc', 'dps', 'exp', 'fps', 'hud', 'loot', 'lvl', 'mana', 'mods', 'npc', 'perk', 'perks', 'pve', 'pvp', 'respawn', 'xbox']

// A short text (this many letters) with no real word in it has to be read with at least this confidence. Nothing is lost when it is a name after
// all: the translation of a name is the same name.
const SHORT_LETTERS = 7
const SHORT_SURE = 85
// ... a longer one with at least this
const LONG_SURE = 72
// This part of the letters in real words, and the text is real
const REAL_SHARE = 0.34

export function setRealWords(text: string | null): void {
    words = text === null ? null : new Set(text.split(/\r?\n/).filter(word => word !== '').concat(GAME_WORDS))
}

export function loadRealWords(): void {
    if(words !== null || loading || typeof window === 'undefined' || typeof fetch === 'undefined'){
        return
    }
    loading = true
    fetch(new URL('/translator/words-en.txt', window.location.href).href).then((response) => {
        if(!response.ok){
            throw new Error('HTTP ' + response.status)
        }
        return response.text()
    }).then(setRealWords).catch((error) => {
        console.warn('Translator: the list of words was not loaded:', error)
    }).finally(() => {
        loading = false
    })
}

function isReal(token: string, list: Set<string>): boolean {
    const word = token.toLowerCase().replace(/'(s|re|ll|ve|d|t|m)$/, '')
    return list.has(word) || (word.length > 4 && (list.has(word.replace(/s$/, '')) || list.has(word.replace(/(ed|ing)$/, '')) || list.has(word.replace(/(ed|ing)$/, 'e'))))
}

/** Is this an English word? null: the list of words is not there. */
export function isKnownWord(token: string): boolean | null {
    return words === null ? null : isReal(token, words)
}

/** Is this reading no text at all, but a piece of the picture that looks like letters? */
export function isMadeUp(text: string, confidence: number, source: string): boolean {
    if(words === null || source !== 'en' || confidence >= SHORT_SURE){
        return false
    }
    let letters = 0
    let real = 0
    for(const token of text.split(/[^A-Za-z']+/)){
        if(token.length >= 2){
            letters += token.length
            real += isReal(token, words) ? token.length : 0
        }
    }
    if(letters > 0 && real / letters >= REAL_SHARE){
        return false
    }
    return confidence < (letters <= SHORT_LETTERS ? SHORT_SURE : LONG_SURE)
}
