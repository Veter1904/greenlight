import { Region } from './geometry'

/**
 * Is a text still there, whatever moves behind it? The text pixels of a look (see scout.ts) hold pieces of the picture behind the letters, so when the camera
 * turns they say that everything has changed. The letters themselves have not: along their edges the picture is still lighter (or darker) inside than outside.
 * An anchor remembers such pairs of points of a text that was read, and looks for them in the picture.
 */
export interface Anchor {
    // Pairs of points: the one in the letter (from the middle of the text, straightened, in pixels of the look) and the way to the one next to the letter
    x: Float32Array;
    y: Float32Array;
    ox: Int8Array;
    oy: Int8Array;
    // Which piece of the text (from left to right, line by line) the pair belongs to
    piece: Uint8Array;
    pieces: number;
    count: number;
    // The width of the look it was made of, the middle of the text (fractions) and its size (fractions)
    width: number;
    cx: number;
    cy: number;
    w: number;
    h: number;
    slope: number;
    light: boolean;
    // How bright the letters are
    ink: number;
}

export type AnchorState = 'there' | 'hidden' | 'gone'

const MAX_PAIRS = 640
const MIN_PAIRS = 40
// The point outside is this many pixels away from the one in the letter
const STEP = 3
// The letter must be this much lighter (darker) than what is next to it, and not further than this from its own brightness
const CONTRAST = 10
const INK_NEAR = 80
// This share of the pairs that can be seen must hold in the whole text and in every piece of it (a word that has changed is a piece that does not hold)
// (the same text: 0.8 and more, another text at the same place: 0.3 to 0.4)
const HOLDS = 0.68
// A text that holds this well where it was is not looked for around that place
const HOLDS_WELL = 0.8
// Letters that have changed their colour (a line of a menu that is chosen) are still the same letters: this share of the pairs has an edge, all the same way
const SHAPE_HOLDS = 0.65
const PIECE_HOLDS = 0.55
const PIECE_MIN = 8
// With fewer pairs that can be seen (white letters over a white wall) nothing can be said
const SEEN = 0.4
const MAX_PIECES = 32

function luma(pixels: Uint8ClampedArray, offset: number): number {
    return pixels[offset] * 0.299 + pixels[offset + 1] * 0.587 + pixels[offset + 2] * 0.114
}

/**
 * `mask` is the straightened piece (or the whole picture) with the text pixels, `box` the place of the text in it (fractions of the mask), `scan` the same place in
 * the look (fractions). `keep` says which points (fractions of the box) belong to the lines that were read, `lines` how many lines there are.
 */
export function makeAnchor(mask: Uint8Array, maskWidth: number, maskHeight: number, box: Region, scan: Region, slope: number, light: boolean, pixels: Uint8ClampedArray, width: number, height: number, keep: (x: number, y: number) => boolean, lines = 1): Anchor | null {
    const x0 = Math.max(STEP, Math.floor(box.x * maskWidth))
    const y0 = Math.max(STEP, Math.floor(box.y * maskHeight))
    const x1 = Math.min(maskWidth - STEP, Math.ceil((box.x + box.w) * maskWidth))
    const y1 = Math.min(maskHeight - STEP, Math.ceil((box.y + box.h) * maskHeight))
    const w = x1 - x0
    const h = y1 - y0
    if(w < 8 || h < 6 || pixels.length < width * height * 4){
        return null
    }
    const found: number[] = []
    for(let y = y0; y < y1; y++){
        for(let x = x0; x < x1; x++){
            const at = y * maskWidth + x
            if(mask[at] !== 1 || !keep((x - x0) / w, (y - y0) / h)){
                continue
            }
            for(let way = 0; way < 4; way++){
                const ox = way === 0 ? STEP : way === 1 ? -STEP : 0
                const oy = way === 2 ? STEP : way === 3 ? -STEP : 0
                const outside = (y + oy) * maskWidth + x + ox
                const between = (y + Math.sign(oy) * (STEP - 1)) * maskWidth + x + Math.sign(ox) * (STEP - 1)
                if(mask[outside] !== 1 && mask[between] !== 1){
                    found.push(x, y, ox, oy)
                }
            }
        }
    }
    const total = found.length / 4
    if(total < MIN_PAIRS){
        return null
    }
    const count = Math.min(MAX_PAIRS, total)
    const cx = (scan.x + scan.w / 2) * width
    const cy = (scan.y + scan.h / 2) * height
    const middleX = (box.x + box.w / 2) * maskWidth
    const middleY = (box.y + box.h / 2) * maskHeight
    // About a letter or two wide each, every line on its own (one line of a menu may change and the others stay)
    const rows = Math.max(1, Math.min(8, Math.round(lines)))
    const columns = Math.max(2, Math.min(Math.floor(MAX_PIECES / rows), Math.round(w / Math.max(12, h / rows))))
    const anchor: Anchor = {
        x: new Float32Array(count), y: new Float32Array(count), ox: new Int8Array(count), oy: new Int8Array(count), piece: new Uint8Array(count), pieces: rows * columns, count,
        width, cx: cx / width, cy: cy / height, w: scan.w, h: scan.h, slope, light, ink: 0,
    }
    let ink = 0
    for(let i = 0; i < count; i++){
        const from = Math.floor(i * total / count) * 4
        anchor.x[i] = found[from] - middleX
        anchor.y[i] = found[from + 1] - middleY
        anchor.ox[i] = found[from + 2]
        anchor.oy[i] = found[from + 3]
        anchor.piece[i] = Math.min(rows - 1, Math.floor((found[from + 1] - y0) * rows / h)) * columns + Math.min(columns - 1, Math.floor((found[from] - x0) * columns / w))
        const px = Math.max(0, Math.min(width - 1, Math.round(cx + anchor.x[i])))
        const py = Math.max(0, Math.min(height - 1, Math.round(cy + anchor.y[i] + slope * anchor.x[i])))
        ink += luma(pixels, (py * width + px) * 4)
    }
    anchor.ink = ink / count
    return anchor
}

/**
 * Looks for the letters around the place where they were last. When they are there, the anchor follows them. `score`: the share of the pairs that hold;
 * `recoloured`: the letters are not as they were, but their shapes are there in another colour.
 */
export function findAnchor(anchor: Anchor, pixels: Uint8ClampedArray, width: number, height: number): { state: AnchorState; score: number; recoloured?: boolean } {
    if(pixels.length < width * height * 4){
        return { state: 'gone', score: 0 }
    }
    const scale = width / anchor.width
    const cx = anchor.cx * width
    const cy = anchor.cy * height
    const sign = anchor.light ? 1 : -1
    const held = new Uint16Array(anchor.pieces)
    const seen = new Uint16Array(anchor.pieces)
    const look = (dx: number, dy: number, slope: number, every: number, byPiece: boolean) => {
        let holds = 0
        let visible = 0
        for(let i = 0; i < anchor.count; i += every){
            const x = Math.round(cx + dx + anchor.x[i] * scale)
            const y = Math.round(cy + dy + (anchor.y[i] + slope * anchor.x[i]) * scale)
            const qx = Math.round(x + anchor.ox[i] * scale)
            const qy = Math.round(y + anchor.oy[i] * scale)
            if(x < 0 || y < 0 || qx < 0 || qy < 0 || x >= width || y >= height || qx >= width || qy >= height){
                continue
            }
            const inside = luma(pixels, (y * width + x) * 4)
            const difference = sign * (inside - luma(pixels, (qy * width + qx) * 4))
            const near = Math.abs(inside - anchor.ink) < INK_NEAR
            // The picture behind is as bright as the letters: nothing is seen here
            if(near && Math.abs(difference) <= CONTRAST){
                continue
            }
            visible++
            const good = near && difference > CONTRAST
            if(good){
                holds++
            }
            if(byPiece){
                seen[anchor.piece[i]]++
                if(good){
                    held[anchor.piece[i]]++
                }
            }
        }
        return { holds, visible, value: holds - (visible - holds) }
    }

    // Roughly first, then exactly
    let best = { dx: 0, dy: 0, slope: anchor.slope, value: -Infinity }
    const rough = Math.max(1, Math.floor(anchor.count / 120))
    const slopes = anchor.slope === 0 ? [0] : [anchor.slope, anchor.slope - 0.012, anchor.slope + 0.012]
    const here = look(0, 0, anchor.slope, 1, false)
    const still = here.visible >= anchor.count * SEEN && here.holds >= here.visible * HOLDS_WELL
    for(const slope of still ? [] : slopes){
        for(let dy = -8; dy <= 8; dy += 2){
            for(let dx = -8; dx <= 8; dx += 2){
                const value = look(dx, dy, slope, rough, false).value
                if(value > best.value){
                    best = { dx, dy, slope, value }
                }
            }
        }
    }
    const from = { ...best }
    best.value = -Infinity
    for(const slope of still ? [] : anchor.slope === 0 ? [0] : [from.slope, from.slope - 0.006, from.slope + 0.006]){
        for(let dy = -1; dy <= 1; dy++){
            for(let dx = -1; dx <= 1; dx++){
                const value = look(from.dx + dx, from.dy + dy, slope, 1, false).value
                if(value > best.value){
                    best = { dx: from.dx + dx, dy: from.dy + dy, slope, value }
                }
            }
        }
    }
    if(still){
        best = { dx: 0, dy: 0, slope: anchor.slope, value: here.value }
    }
    const result = look(best.dx, best.dy, best.slope, 1, true)
    const score = result.visible === 0 ? 0 : result.holds / result.visible
    if(result.visible < anchor.count * SEEN){
        return { state: 'hidden', score }
    }
    if(score < HOLDS){
        return { state: 'gone', score, recoloured: sameShapes(anchor, pixels, width, height) }
    }
    for(let i = 0; i < anchor.pieces; i++){
        if(seen[i] >= PIECE_MIN && held[i] < seen[i] * PIECE_HOLDS){
            return { state: 'gone', score }
        }
    }
    anchor.cx = (cx + best.dx) / width
    anchor.cy = (cy + best.dy) / height
    anchor.slope = best.slope
    return { state: 'there', score }
}

/** Are the edges of the letters where they were, whatever their colours are now? */
function sameShapes(anchor: Anchor, pixels: Uint8ClampedArray, width: number, height: number): boolean {
    const scale = width / anchor.width
    for(let dy = -2; dy <= 2; dy++){
        for(let dx = -2; dx <= 2; dx++){
            let lighter = 0
            let darker = 0
            let all = 0
            for(let i = 0; i < anchor.count; i += 2){
                const x = Math.round(anchor.cx * width + dx + anchor.x[i] * scale)
                const y = Math.round(anchor.cy * height + dy + (anchor.y[i] + anchor.slope * anchor.x[i]) * scale)
                const qx = Math.round(x + anchor.ox[i] * scale)
                const qy = Math.round(y + anchor.oy[i] * scale)
                if(x < 0 || y < 0 || qx < 0 || qy < 0 || x >= width || y >= height || qx >= width || qy >= height){
                    continue
                }
                all++
                const difference = luma(pixels, (y * width + x) * 4) - luma(pixels, (qy * width + qx) * 4)
                if(difference > CONTRAST){
                    lighter++
                } else if(difference < -CONTRAST){
                    darker++
                }
            }
            if(all > 0 && Math.max(lighter, darker) >= all * SHAPE_HOLDS){
                return true
            }
        }
    }
    return false
}
