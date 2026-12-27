import type { OcrLine, OcrWord } from './ocr'
import { isKnownWord } from './realwords'

// What stands right before (or after) a line of a talk and is not a part of it. The picture behind a subtitle is alive, and a stroke or a corner of it
// next to the first letter is read as "Pd", "4" or "V.": the line "- Enough wasted time" comes out as "Pd - Enough wasted time". Such a scrap is short,
// is no word, and mostly looks unlike the words of the line: another height, a wider gap, a reader that is not sure.

const NOT_ALNUM = new RegExp('[^\\p{L}\\p{N}]', 'gu')
const DASH = /^[-\u2013\u2014]+$/
const DASHED = /^[-\u2013\u2014]+["'\u201c]?[A-Z0-9]/
const STARTS = /^["'\u201c(\u00bf\u00a1]?[A-Z0-9]/
// Strokes of the picture: no line of a talk starts or ends with one
const STROKES = /^[/\\|~_=+<>*^{}\[\]]+$/
const SENTENCE_END = /[.!?\u2026]["'\u201d)]?$/
// Short, not in a list of words, and still something people say or are called
const SPOKEN = new Set(['dr', 'mr', 'ms', 'mrs', 'st', 'lt', 'sgt', 'jr', 'sr', 'mt', 'hm', 'hmm', 'mm', 'mmm', 'uh', 'um', 'oh', 'ah', 'eh', 'er', 'ow', 'aw', 'ha', 'heh', 'huh', 'sh', 'shh', 'psst', 'pst', 'tsk', 'ugh', 'ok', 'no', 'yo', 'hey', 'tv', 'ai', 'id', 'pc'])

const DASH_SCRAP = 3
const SCRAP = 2
const MOST_SCRAPS = 3
const REST_WORDS = 3
const UNSURE = 80
const VERY_UNSURE = 65
const HEIGHT_OFF = 0.25
const GAP_OFF = 1

const bare = (word: OcrWord): string => word.text.replace(NOT_ALNUM, '')
const heightOf = (word: OcrWord): number => word.bbox.y1 - word.bbox.y0

/** The height of the capital letters of a line: the middle one of its longer words. */
function usualHeight(words: OcrWord[]): number {
    const heights = words.filter(word => bare(word).length >= 3).map(heightOf).sort((a, b) => a - b)
    return heights.length === 0 ? 0 : heights[Math.floor((heights.length - 1) / 2)]
}

function isScrap(word: OcrWord, longest: number): boolean {
    const text = bare(word)
    if(text.length === 0){
        return true
    }
    if(text.length > longest || SPOKEN.has(text.toLowerCase())){
        return false
    }
    if(/^[0-9]+$/.test(text)){
        return true
    }
    if(text === 'I' || text === 'A'){
        return word.confidence < VERY_UNSURE
    }
    // Without a list of words (another language) only letters that cannot be a word are a scrap
    const known = text.length === 1 ? false : (isKnownWord(text) ?? /[aeiouy\u00c0-\u024f\u0400-\u04ff]/i.test(text))
    return !known || word.confidence < VERY_UNSURE
}

function looksOdd(word: OcrWord, gap: number, usual: number): boolean {
    return word.confidence < UNSURE || usual > 0 && (Math.abs(heightOf(word) / usual - 1) > HEIGHT_OFF || gap > usual * GAP_OFF)
}

/** Does this look like a sentence in small letters (not a title, a menu entry or a name)? */
function isSentence(words: OcrWord[]): boolean {
    const letters = words.map(word => word.text.replace(/^[^A-Za-z]+/, '')).filter(text => text !== '')
    return letters.length >= REST_WORDS && letters.filter(text => text[0] === text[0].toLowerCase()).length >= letters.length / 2
}

/** The words of a line of a talk without the scraps of the picture at its ends. */
export function withoutScraps(words: OcrWord[]): OcrWord[] {
    let rest = words
    while(rest.length > REST_WORDS && STROKES.test(rest[0].text)){
        rest = rest.slice(1)
    }
    while(rest.length > REST_WORDS && STROKES.test(rest[rest.length - 1].text)){
        rest = rest.slice(0, -1)
    }
    const usual = usualHeight(words)

    // "Pd - Enough": a talk that is written with a dash starts at the dash
    const dash = rest.findIndex((word, index) => index > 0 && (DASH.test(word.text) ? STARTS.test(rest[index + 1]?.text ?? '') : DASHED.test(word.text)))
    if(dash > 0 && dash <= MOST_SCRAPS && rest.length - dash >= REST_WORDS && rest.slice(0, dash).every(word => isScrap(word, DASH_SCRAP))){
        rest = rest.slice(dash)
    }

    // "4 Enough wasted time": a number is followed by a small letter ("4 soldiers"), a sentence starts with a capital
    for(let i = 0; i < MOST_SCRAPS && rest.length > REST_WORDS; i++){
        const [first, next] = rest
        if(DASH.test(first.text) || !isScrap(first, SCRAP) || !STARTS.test(next.text) || !isSentence(rest.slice(1)) || !looksOdd(first, next.bbox.x0 - first.bbox.x1, usual)){
            break
        }
        rest = rest.slice(1)
    }

    // "... the privacy I have. 4": after the end of the sentence
    for(let i = 0; i < MOST_SCRAPS && rest.length > REST_WORDS; i++){
        const last = rest[rest.length - 1]
        const before = rest[rest.length - 2]
        if(!SENTENCE_END.test(before.text) || !isScrap(last, SCRAP) || !looksOdd(last, last.bbox.x0 - before.bbox.x1, usual)){
            break
        }
        rest = rest.slice(0, -1)
    }

    return rest
}

/** A line of a talk without the scraps at its ends (its box too: the plate covers the text, not the scrap). */
export function trimLine(line: OcrLine): OcrLine {
    if(line.words === undefined){
        return line
    }
    const words = withoutScraps(line.words)
    if(words.length === line.words.length){
        return line
    }
    return {
        ...line,
        words,
        text: words.map(word => word.text).join(' '),
        bbox: {
            x0: Math.min(...words.map(word => word.bbox.x0)),
            y0: Math.min(...words.map(word => word.bbox.y0)),
            x1: Math.max(...words.map(word => word.bbox.x1)),
            y1: Math.max(...words.map(word => word.bbox.y1)),
        },
    }
}

// The word "I" in a font without serifs is a plain stroke, and the reader calls it "|" or "l"
const STROKE = /^[|l]$/
const STROKE_HEIGHT = [0.7, 1.2]
const STROKE_GAP = 0.9
const AFTER_I = new Set(("am will would was have had can could do did don't didn't can't won't couldn't wouldn't haven't wasn't know think want need look see hope wish just never always guess mean love hate like "
    + 'told said got get swear should must might used thought saw heard feel really also only still suppose believe remember understand promise found made went came').split(' '))

/** English: a stroke of the height of the letters between the words of a line is the word "I" ("- | will not" is "- I will not"). */
export function mendI(words: OcrWord[]): OcrWord[] {
    const usual = usualHeight(words)
    return words.map((word, index) => {
        const next = words[index + 1]
        if(!STROKE.test(word.text) || next === undefined || usual === 0 || !/^[a-z']/.test(next.text)){
            return word
        }
        const previous = words[index - 1]
        // (the picture behind the text makes some words taller than they are: the word next to it is asked too)
        const like = (other: number) => heightOf(word) > other * STROKE_HEIGHT[0] && heightOf(word) < other * STROKE_HEIGHT[1]
        const fits = (like(usual) || like(heightOf(next))) && next.bbox.x0 - word.bbox.x1 < usual * STROKE_GAP
            && (previous === undefined || word.bbox.x0 - previous.bbox.x1 < usual * STROKE_GAP)
        // At the start of a line it may be the edge of something: only before a word that goes with "I"
        const believed = previous !== undefined || AFTER_I.has(next.text.toLowerCase().replace(/[^a-z']/g, ''))
        return fits && believed ? { ...word, text: 'I' } : word
    })
}
