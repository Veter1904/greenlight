import type { TranslatedSegment, TranslatorResult } from './engine'
import type { Region } from './geometry'

// The look of a window the player has set for subtitles. A conversation is read line by line, so every line has to look the same: the size and the
// colours are not measured anew for each line (a line without tall letters, a bright picture behind the text) but belong to the window.

export const SUBTITLE_BACKGROUND: [number, number, number] = [12, 15, 22]
export const SUBTITLE_FOREGROUND = '#ffffff'

// The size is the middle one of this many lines, and the shown size moves only when the middle one is this far from it (another game, another size)
const SIZE_LINES = 9
const SIZE_CHANGED = 0.18
// ... and only when so many lines say so (the size that is remembered from the last time is trusted longer than the first line that was read)
const SIZE_SURE = 4
const SIZE_SURE_NEW = 2
// "Run!" has no letters that go down and is measured smaller: only longer lines say how big the text is (any line does, when there is nothing else)
const SIZE_LETTERS = 12
const NOT_LETTER = new RegExp('[^\\p{L}]', 'gu')
// A line that takes nearly the whole window says nothing about whether the subtitles are centred
const WIDE_LINE = 0.7

// A letter is about this wide (of the size of the text), a row starts this far below the one above it, and the last row of a text is not full
const LETTER_WIDTH = 0.53
const ROW_PITCH = 1.25
const MOST_ROWS = 5
const ROW_FILLED = 0.88

/**
 * The size of the letters of a subtitle (a fraction of the height), from the box of the whole text. The width of the box and the number of letters
 * say how many rows it has: with one row too many or too few the letters would be several times too wide or too narrow. The rows themselves are
 * not counted in the pixels, where a living picture between the letters joins two rows or cuts one.
 */
export function letterSize(segment: TranslatedSegment, aspect: number): number {
    const letters = Math.max(1, segment.original.length)
    let best = segment.lineHeight
    let least = Infinity
    for(let rows = 1; rows <= MOST_ROWS; rows++){
        const byHeight = segment.rect.h / (1 + (rows - 1) * ROW_PITCH)
        const byWidth = segment.rect.w * aspect * rows * (rows > 1 ? ROW_FILLED : 1) / (letters * LETTER_WIDTH)
        const differs = Math.abs(Math.log(byWidth / byHeight))
        if(differs < least){
            least = differs
            best = byHeight
        }
    }
    return best
}

export class SubtitleLook {
    _sizes: number[] = []
    _size = 0
    // The size comes from a short line only
    _guess = true
    _centered: boolean | undefined
    _measured = ''
    _known = false
    _onSize: ((size: number) => void) | undefined

    /** `size`: the size this window had the last time (a fraction of the height); `onSize` is told when it is another one. */
    constructor(size?: number, onSize?: (size: number) => void) {
        if(size !== undefined && size > 0.005 && size < 0.2){
            this._size = size
            this._guess = false
            this._known = true
        }
        this._onSize = onSize
    }

    /** The same result with the look of this window: one size, one pair of colours, one alignment. `aspect`: width / height of the picture. */
    apply(result: TranslatorResult | null, region: Region, aspect: number): TranslatorResult | null {
        if(result === null || result.segments.length === 0){
            return result
        }

        // The same lines are told again and again while they are on the screen: they are measured once
        const key = result.segments.map(segment => segment.original).join('\n')
        if(key !== this._measured){
            this._measured = key
            result.segments.forEach((segment) => {
                this._measure(segment.original, letterSize(segment, aspect))
                if(segment.rect.w < region.w * WIDE_LINE){
                    this._centered = segment.centered
                }
            })
        }

        return {
            ...result,
            segments: result.segments.map(segment => ({
                ...segment,
                lineHeight: this._size,
                background: SUBTITLE_BACKGROUND,
                foreground: SUBTITLE_FOREGROUND,
                centered: segment.rect.w < region.w * WIDE_LINE ? segment.centered : (this._centered ?? segment.centered),
            })),
        }
    }

    _measure(text: string, height: number) {
        if(!(height > 0)){
            return
        }
        if(text.replace(NOT_LETTER, '').length < SIZE_LETTERS){
            if(this._size === 0){
                this._size = height
            }
            return
        }

        this._sizes = this._sizes.concat(height).slice(-SIZE_LINES)
        if(this._guess){
            this._guess = false
            this._setSize(height)
            return
        }

        const sorted = this._sizes.slice().sort((a, b) => a - b)
        const middle = sorted[Math.floor((sorted.length - 1) / 2)]
        if(this._sizes.length >= (this._known ? SIZE_SURE : SIZE_SURE_NEW) && Math.abs(middle - this._size) > this._size * SIZE_CHANGED){
            this._setSize(middle)
        }
    }

    _setSize(size: number) {
        this._size = size
        this._onSize?.(size)
    }
}

// A row of the translation (of the size of its letters) and the padding of its plate, as in translator.css
const SUBTITLE_ROW = 1.22
const SUBTITLE_PADDING = 12

// The size of the letters of each window is remembered on this device, so the first line of the next game already has it
const MEMORY = 'translator_subtitle_size_'

export function rememberedLook(index: number): SubtitleLook {
    let size: number | undefined
    try {
        size = Number(window.localStorage.getItem(MEMORY + index)) || undefined
    } catch(error) { /* it is measured anew */ }

    return new SubtitleLook(size, (value) => {
        try {
            window.localStorage.setItem(MEMORY + index, value.toFixed(5))
        } catch(error) { /* only for this time then */ }
    })
}

/** Where a subtitle is put (pixels of the screen) and how big its letters are. */
export interface SubtitlePlace {
    size: number;
    top: number;
    height: number;
    rows: number;
}

/**
 * The size stays, the text takes as many rows as it needs: it grows downwards to the bottom of its window, then upwards (a subtitle is at the bottom of
 * the screen), but not over another text of the window. Only a text that has no room at all is made smaller.
 * `rowsAt` tells how many rows the text takes at a size.
 */
export function placeSubtitle(options: { size: number; top: number; height: number; above: number; below: number; bottom: number; rowsAt: (size: number) => number }): SubtitlePlace {
    const { top, height, above, below, bottom, rowsAt } = options
    const lowest = Math.min(below, Math.max(bottom, top + height))
    const room = Math.max(height, lowest - Math.min(above, top))
    const smallest = options.size * 0.6

    let size = options.size
    let rows = rowsAt(size)
    let needed = Math.max(height, rows * size * SUBTITLE_ROW + SUBTITLE_PADDING)
    while(needed > room && size > smallest){
        size = Math.max(smallest, size * 0.94)
        rows = rowsAt(size)
        needed = Math.max(height, rows * size * SUBTITLE_ROW + SUBTITLE_PADDING)
    }
    needed = Math.min(needed, room)

    return { size, rows, height: needed, top: top + needed > lowest ? lowest - needed : top }
}
