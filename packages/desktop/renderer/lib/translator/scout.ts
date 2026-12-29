import { Polarity, inkMasks } from './ink'

/**
 * The "scout" of the adaptive translator: looks at the whole picture and finds the places that look like text
 * (rows of letters), so the translator does not have to be told where the subtitles are.
 * It only looks at the shape of the text-coloured ink; whether it is really text is decided later by the text reader.
 */

// What a block is, judged by where it is: a subtitle (centred, in the lower part), a message in a corner or at the
// side of the screen (a notification, an achievement), or any other text (a menu, a sign, a label)
export type BlockRole = 'subtitle' | 'notice' | 'other'

export interface TextBlock {
    // Fractions of the picture that was looked at
    x: number;
    y: number;
    w: number;
    h: number;
    polarity: Polarity;
    role: BlockRole;
    // How sure it is that this is text (bigger is better)
    score: number;
    // The text sits on a "plate": a panel of the interface with a flat background that has edges (a message box, a task list)
    plate: boolean;
    // The panel of the interface the text sits on (fractions of the picture), when its edges were found
    panel?: { x: number; y: number; w: number; h: number };
    stats?: { fill: number; ratio: number; onShare: number };
    // Found by the detector of the modern reader (not by the scout): it is read in its natural colours, in one go
    detected?: boolean;
    // A line that is not level (the interface of some games leans): how far it goes down for every pixel to the right. The box is then the
    // box of the straightened line, around the middle of the line.
    slope?: number;
    // ... and which of the slopes it was found with (the measured one is a little different)
    foundWith?: number;
}

// The picture is looked at in cells of CELL x CELL pixels: a cell is "on" when it holds some text-coloured ink
const CELL = 4
const MIN_CELL_INK = 3
// Letters of a word, and words of a line, are joined when they are at most this many cells apart (sideways / up and down)
const GAP_CELLS = 3
const VERTICAL_GAP_CELLS = 1
// More ink than this is a busy picture (a bright sky, a snowstorm), not text
const MAX_INK_SHARE = 0.2

// What a row of letters looks like: not too thin, not too tall, much wider than tall, with gaps between the letters
const MIN_HEIGHT_CELLS = 3
const MIN_WIDTH_CELLS = 6
const MIN_ASPECT = 1.2
const MAX_BLOCK_HEIGHT = 0.3
const MIN_FILL = 0.06
const MAX_FILL = 0.55
// Text stands out from what is around it: there is this many times more ink inside the block than in the ring around it
// (leaves, snow, sparkles are everywhere in the picture, text is not)
const RING_RATIO = 3.5
// ... and short words must stand out even more, and a row of text is mostly made of letters (a share of the cells is ink)
const SMALL_WIDTH_CELLS = 16
const SMALL_RING_RATIO = 6
const MIN_ON_SHARE_ROW = 0.3
const MIN_ON_SHARE_BLOCK = 0.2
const BUSY_ON_SHARE = 0.45
// Two blocks on the same place are the same text only when they are about the same size (the bigger one at most this many times the area)
const SAME_PLACE_AREA = 3
const BUSY_RATIO = 0.9
const BUSY_SCORE_RATIO = 2.5
// How strongly the ink inside must be more than around for a line to need fewer 'on' cells
const STRONG_RATIO = 15
// A plate: the background around the text is this flat (the spread of the brightness) and differs from what lies beyond it
const PLATE_FLAT = 20
const PLATE_EDGE = 12
// The panel of a plate grows outwards in steps while the strip beyond it is as flat as the plate; it ends at an edge
const PANEL_STEP = 4
const PANEL_MAX_GROW = 0.25
const PANEL_SAME = 16
const PANEL_FLAT = 30
// A block as wide as the picture is a horizon or a bar, not text
const MAX_BLOCK_WIDTH = 0.88
// Rows of text one under another (lines of one subtitle, one message) are one block when they are this close
const LINE_GAP = 1.1
const MAX_BLOCKS = 10
// A block that scores less than this (per pixel of the width of the picture) is noise: 90 on a picture 1280 wide
const MIN_SCORE_PER_PIXEL = 0.04

interface Part {
    x0: number;
    y0: number;
    x1: number;
    y1: number;
    ink: number;
    on: number;
    polarity: Polarity;
    // The height (cells) of one row of letters: lines that are already merged into a block are compared with the next line by it
    row?: number;
}

interface RingStats {
    mean: number;
    spread: number;
    count: number;
}

// The brightness of the background (the pixels that are not text) in the frame between two rectangles
function ringStats(data: Uint8ClampedArray, mask: Uint8Array, width: number, height: number, inner: number[], outer: number[]): RingStats {
    let sum = 0
    let sumSquares = 0
    let count = 0

    const y0 = Math.max(0, outer[1])
    const y1 = Math.min(height, outer[3])
    const x0 = Math.max(0, outer[0])
    const x1 = Math.min(width, outer[2])

    for(let y = y0; y < y1; y += 2){
        for(let x = x0; x < x1; x += 2){
            if(x >= inner[0] && x < inner[2] && y >= inner[1] && y < inner[3]){
                continue
            }
            const index = y * width + x
            if(mask[index] === 1){
                continue
            }
            const luma = (data[index * 4] * 299 + data[index * 4 + 1] * 587 + data[index * 4 + 2] * 114) / 1000
            sum += luma
            sumSquares += luma * luma
            count++
        }
    }

    if(count === 0){
        return { mean: 0, spread: 255, count: 0 }
    }
    const mean = sum / count
    return { mean, spread: Math.sqrt(Math.max(0, sumSquares / count - mean * mean)), count }
}

/** Is the text on a plate? The background right around it is flat, and a little further away it is different. */
function hasPlate(data: Uint8ClampedArray, mask: Uint8Array, width: number, height: number, box: { x0: number; y0: number; x1: number; y1: number }): boolean {
    const pad = Math.min(14, Math.max(4, Math.round((box.y1 - box.y0) * 0.35)))
    const text = [box.x0, box.y0, box.x1, box.y1]
    const near = [box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad]
    const far = [box.x0 - 2 * pad, box.y0 - 2 * pad, box.x1 + 2 * pad, box.y1 + 2 * pad]

    const inside = ringStats(data, mask, width, height, text, near)
    const outside = ringStats(data, mask, width, height, near, far)
    if(inside.count < 30 || outside.count < 30){
        return false
    }

    return inside.spread <= PLATE_FLAT && (Math.abs(inside.mean - outside.mean) >= PLATE_EDGE || outside.spread >= inside.spread * 1.8 + 6)
}

/**
 * The panel a text sits on: the rectangle around the text whose background is as flat as the plate, up to the edge where
 * the background changes. null when the edges are not clear (the background goes on and on, or the plate is cut off).
 */
function findPanel(data: Uint8ClampedArray, mask: Uint8Array, width: number, height: number, box: { x0: number; y0: number; x1: number; y1: number }): { x0: number; y0: number; x1: number; y1: number } | null {
    const pad = Math.min(14, Math.max(4, Math.round((box.y1 - box.y0) * 0.35)))
    const base = ringStats(data, mask, width, height, [box.x0, box.y0, box.x1, box.y1], [box.x0 - pad, box.y0 - pad, box.x1 + pad, box.y1 + pad])
    if(base.count < 30){
        return null
    }

    const rect = { x0: box.x0, y0: box.y0, x1: box.x1, y1: box.y1 }
    const none = [0, 0, 0, 0]
    const growX = Math.round(width * PANEL_MAX_GROW)
    const growY = Math.round(height * PANEL_MAX_GROW)
    const same = (strip: number[]) => {
        const stats = ringStats(data, mask, width, height, none, strip)
        return stats.count >= 8 && Math.abs(stats.mean - base.mean) <= PANEL_SAME && stats.spread <= PANEL_FLAT
    }

    // Per side: still growing / stopped at an edge / stopped at the limit
    const state = { left: 'grow', right: 'grow', top: 'grow', bottom: 'grow' } as Record<string, string>
    for(let round = 0; round < 80 && Object.values(state).includes('grow'); round++){
        if(state.left === 'grow'){
            if(box.x0 - rect.x0 >= growX || rect.x0 - PANEL_STEP < 0){ state.left = rect.x0 - PANEL_STEP < 0 ? 'edge' : 'limit' }
            else if(same([rect.x0 - PANEL_STEP, rect.y0, rect.x0, rect.y1])){ rect.x0 -= PANEL_STEP } else { state.left = 'edge' }
        }
        if(state.right === 'grow'){
            if(rect.x1 - box.x1 >= growX || rect.x1 + PANEL_STEP > width){ state.right = rect.x1 + PANEL_STEP > width ? 'edge' : 'limit' }
            else if(same([rect.x1, rect.y0, rect.x1 + PANEL_STEP, rect.y1])){ rect.x1 += PANEL_STEP } else { state.right = 'edge' }
        }
        if(state.top === 'grow'){
            if(box.y0 - rect.y0 >= growY || rect.y0 - PANEL_STEP < 0){ state.top = rect.y0 - PANEL_STEP < 0 ? 'edge' : 'limit' }
            else if(same([rect.x0, rect.y0 - PANEL_STEP, rect.x1, rect.y0])){ rect.y0 -= PANEL_STEP } else { state.top = 'edge' }
        }
        if(state.bottom === 'grow'){
            if(rect.y1 - box.y1 >= growY || rect.y1 + PANEL_STEP > height){ state.bottom = rect.y1 + PANEL_STEP > height ? 'edge' : 'limit' }
            else if(same([rect.x0, rect.y1, rect.x1, rect.y1 + PANEL_STEP])){ rect.y1 += PANEL_STEP } else { state.bottom = 'edge' }
        }
    }

    // A clear panel: it ended at an edge on every side (not because it was cut short), and it is bigger than the text
    if(Object.values(state).some(value => value !== 'edge')){
        return null
    }
    const textArea = (box.x1 - box.x0) * (box.y1 - box.y0)
    const panelArea = (rect.x1 - rect.x0) * (rect.y1 - rect.y0)
    return panelArea >= textArea * 1.15 ? rect : null
}

function overlapShare(a: { x: number; y: number; w: number; h: number }, b: { x: number; y: number; w: number; h: number }): number {
    const width = Math.min(a.x + a.w, b.x + b.w) - Math.max(a.x, b.x)
    const height = Math.min(a.y + a.h, b.y + b.h) - Math.max(a.y, b.y)
    if(width <= 0 || height <= 0){
        return 0
    }
    return (width * height) / Math.max(1e-9, Math.min(a.w * a.h, b.w * b.h))
}

/** Where on the screen a block is tells what it is for. */
export function classify(block: { x: number; y: number; w: number; h: number }): BlockRole {
    const centerX = block.x + block.w / 2
    const centerY = block.y + block.h / 2

    if(Math.abs(centerX - 0.5) <= 0.14 && (centerY >= 0.55 || centerY <= 0.14) && block.h <= 0.22 && block.w >= 0.12){
        return 'subtitle'
    }

    if((centerX < 0.4 || centerX > 0.6) && (centerY < 0.32 || centerY > 0.68)){
        return 'notice'
    }

    return 'other'
}

interface Parts {
    parts: Part[];
    ink: Uint16Array;
    columns: number;
    rows: number;
}

function partsOfMask(mask: Uint8Array, width: number, height: number, polarity: Polarity): Parts {
    const columns = Math.floor(width / CELL)
    const rows = Math.floor(height / CELL)
    if(columns < 8 || rows < 4){
        return { parts: [], ink: new Uint16Array(0), columns, rows }
    }

    const ink = new Uint16Array(columns * rows)
    for(let y = 0; y < rows * CELL; y++){
        const base = Math.floor(y / CELL) * columns
        for(let x = 0; x < columns * CELL; x++){
            if(mask[y * width + x] === 1){
                ink[base + Math.floor(x / CELL)]++
            }
        }
    }
    return partsOfCells(ink, columns, rows, polarity)
}

/** The connected pieces of a grid of cells (how many text pixels every cell holds). */
function partsOfCells(ink: Uint16Array, columns: number, rows: number, polarity: Polarity): Parts {
    const on = new Uint8Array(columns * rows)
    for(let i = 0; i < on.length; i++){
        on[i] = ink[i] >= MIN_CELL_INK ? 1 : 0
    }

    // Join the letters of a row: close the gaps sideways, then a little up and down
    const wide = new Uint8Array(on)
    for(let y = 0; y < rows; y++){
        let last = -1
        for(let x = 0; x < columns; x++){
            if(on[y * columns + x] === 0){
                continue
            }
            if(last >= 0 && x - last > 1 && x - last - 1 <= GAP_CELLS){
                for(let fill = last + 1; fill < x; fill++){
                    wide[y * columns + fill] = 1
                }
            }
            last = x
        }
    }

    const joined = new Uint8Array(wide)
    for(let x = 0; x < columns; x++){
        let last = -1
        for(let y = 0; y < rows; y++){
            if(wide[y * columns + x] === 0){
                continue
            }
            if(last >= 0 && y - last > 1 && y - last - 1 <= VERTICAL_GAP_CELLS){
                for(let fill = last + 1; fill < y; fill++){
                    joined[fill * columns + x] = 1
                }
            }
            last = y
        }
    }

    // Connected pieces of joined cells
    const parts: Part[] = []
    const seen = new Uint8Array(columns * rows)
    const stack = new Int32Array(columns * rows)

    for(let start = 0; start < joined.length; start++){
        if(joined[start] === 0 || seen[start] === 1){
            continue
        }

        let top = 0
        stack[top++] = start
        seen[start] = 1

        let x0 = columns, y0 = rows, x1 = 0, y1 = 0, total = 0, onCells = 0
        while(top > 0){
            const cell = stack[--top]
            const cx = cell % columns
            const cy = (cell - cx) / columns
            total += ink[cell]
            onCells += on[cell]
            if(cx < x0){ x0 = cx }
            if(cx > x1){ x1 = cx }
            if(cy < y0){ y0 = cy }
            if(cy > y1){ y1 = cy }

            if(cx > 0 && joined[cell - 1] === 1 && seen[cell - 1] === 0){ seen[cell - 1] = 1; stack[top++] = cell - 1 }
            if(cx < columns - 1 && joined[cell + 1] === 1 && seen[cell + 1] === 0){ seen[cell + 1] = 1; stack[top++] = cell + 1 }
            if(cy > 0 && joined[cell - columns] === 1 && seen[cell - columns] === 0){ seen[cell - columns] = 1; stack[top++] = cell - columns }
            if(cy < rows - 1 && joined[cell + columns] === 1 && seen[cell + columns] === 0){ seen[cell + columns] = 1; stack[top++] = cell + columns }
        }

        parts.push({ x0, y0, x1: x1 + 1, y1: y1 + 1, ink: total, on: onCells, polarity })
    }

    return { parts, ink, columns, rows }
}

// A part taller than this (fraction of the picture) may be several rows that were joined (a menu: big words one under another whose
// outlines touch) and is cut into rows where there is (almost) no ink
const SPLIT_HEIGHT = 0.15
const SPLIT_VALLEY = 0.12

/** Cuts a tall part into rows at the places where the row of cells has (almost) no ink. */
function splitRows(part: Part, ink: Uint16Array, columns: number): Part[] {
    const counts: number[] = []
    let most = 0
    for(let y = part.y0; y < part.y1; y++){
        let n = 0
        for(let x = part.x0; x < part.x1; x++){
            if(ink[y * columns + x] >= MIN_CELL_INK){
                n++
            }
        }
        counts.push(n)
        most = Math.max(most, n)
    }

    const cut = Math.max(1, most * SPLIT_VALLEY)
    const rows: Part[] = []
    let start = -1
    const flush = (end: number) => {
        if(start >= 0 && end - start >= MIN_HEIGHT_CELLS){
            let x0 = part.x1
            let x1 = part.x0
            let total = 0
            let on = 0
            for(let y = part.y0 + start; y < part.y0 + end; y++){
                for(let x = part.x0; x < part.x1; x++){
                    const value = ink[y * columns + x]
                    total += value
                    if(value >= MIN_CELL_INK){
                        on++
                        x0 = Math.min(x0, x)
                        x1 = Math.max(x1, x)
                    }
                }
            }
            if(x1 >= x0){
                rows.push({ x0, y0: part.y0 + start, x1: x1 + 1, y1: part.y0 + end, ink: total, on, polarity: part.polarity })
            }
        }
        start = -1
    }
    counts.forEach((n, i) => {
        if(n > cut){
            if(start < 0){
                start = i
            }
        } else {
            flush(i)
        }
    })
    flush(counts.length)
    return rows.length > 1 ? rows : [part]
}

// A part wider than the limit for a block is cut where there is a wide empty gap (a row of buttons, a table: not one text)
const SPLIT_GAP_CELLS = 8
// A part wider than this (fraction of the picture) is cut at the empty gaps
const SPLIT_WIDTH = 0.4

/** Cuts a wide part into pieces at the wide empty gaps between columns of cells. */
function splitColumns(part: Part, ink: Uint16Array, columns: number): Part[] {
    const pieces: Part[] = []
    let start = -1
    let empty = 0
    const flush = (end: number) => {
        if(start < 0){
            return
        }
        let y0 = part.y1
        let y1 = part.y0
        let total = 0
        let on = 0
        for(let y = part.y0; y < part.y1; y++){
            for(let x = start; x < end; x++){
                const value = ink[y * columns + x]
                total += value
                if(value >= MIN_CELL_INK){
                    on++
                    y0 = Math.min(y0, y)
                    y1 = Math.max(y1, y)
                }
            }
        }
        if(y1 >= y0 && end - start >= MIN_WIDTH_CELLS){
            pieces.push({ x0: start, y0, x1: end, y1: y1 + 1, ink: total, on, polarity: part.polarity })
        }
        start = -1
    }
    for(let x = part.x0; x < part.x1; x++){
        let n = 0
        for(let y = part.y0; y < part.y1; y++){
            if(ink[y * columns + x] >= MIN_CELL_INK){
                n++
            }
        }
        if(n > 0){
            if(start < 0){
                start = x
            }
            empty = 0
        } else if(start >= 0){
            empty++
            if(empty >= SPLIT_GAP_CELLS){
                flush(x - empty + 1)
                empty = 0
            }
        }
    }
    flush(part.x1 - empty)
    return pieces.length > 1 ? pieces : [part]
}

/** The height of the tallest row of letters in a part (a part may hold several rows whose letters were joined: the rows with ink are counted). */
function rowHeight(part: Part, ink: Uint16Array, columns: number): number {
    const counts: number[] = []
    for(let y = part.y0; y < part.y1; y++){
        let n = 0
        for(let x = part.x0; x < part.x1; x++){
            if(ink[y * columns + x] >= MIN_CELL_INK){
                n++
            }
        }
        counts.push(n)
    }
    const cut = Math.max(0, Math.max(...counts) * SPLIT_VALLEY)
    let tallest = 0
    let run = 0
    for(const n of counts){
        run = n > cut ? run + 1 : 0
        tallest = Math.max(tallest, run)
    }
    return tallest >= MIN_HEIGHT_CELLS ? tallest : part.y1 - part.y0
}

// Lines of text that stand one under another and line up are one block
function mergeLines(parts: Part[], rows: number): Part[] {
    const list = parts.slice()
    let merged = true

    while(merged){
        merged = false

        for(let a = 0; a < list.length && !merged; a++){
            for(let b = a + 1; b < list.length && !merged; b++){
                const first = list[a]
                const second = list[b]
                if(first.polarity !== second.polarity){
                    continue
                }

                const upper = first.y0 <= second.y0 ? first : second
                const lower = upper === first ? second : first
                const gap = lower.y0 - upper.y1
                const smaller = Math.min(upper.y1 - upper.y0, lower.y1 - lower.y0)
                // Letters of a similar size: two lines that are already one block are not "much taller" than the third line of their paragraph
                const upperRow = upper.row ?? upper.y1 - upper.y0
                const lowerRow = lower.row ?? lower.y1 - lower.y0

                // How far apart lines may be goes by the size of their letters. With the same left edge the taller of two rows says it: a short last line
                // without letters that hang down ("wish?") is lower than the lines above it, but it is set as far from them as they are from each other
                const sameStart = Math.abs(upper.x0 - lower.x0) <= 3 && Math.max(upperRow, lowerRow) <= Math.min(upperRow, lowerRow) * 1.7
                const reach = sameStart ? Math.max(smaller, upperRow, lowerRow) : smaller

                // Similar size, close together, one under the other
                if(gap > reach * LINE_GAP || Math.max(upperRow, lowerRow) > Math.min(upperRow, lowerRow) * 2.2 || (lower.y1 - upper.y0) * CELL > MAX_BLOCK_HEIGHT * rows * CELL){
                    continue
                }

                const overlap = Math.min(upper.x1, lower.x1) - Math.max(upper.x0, lower.x0)
                const narrower = Math.min(upper.x1 - upper.x0, lower.x1 - lower.x0)
                const lined = Math.abs(upper.x0 - lower.x0) <= 3 || Math.abs((upper.x0 + upper.x1) - (lower.x0 + lower.x1)) <= 6
                if(overlap < narrower * 0.4 || !lined){
                    continue
                }

                list[a] = {
                    x0: Math.min(first.x0, second.x0),
                    y0: Math.min(first.y0, second.y0),
                    x1: Math.max(first.x1, second.x1),
                    y1: Math.max(first.y1, second.y1),
                    ink: first.ink + second.ink,
                    on: first.on + second.on,
                    polarity: first.polarity,
                    row: Math.max(upperRow, lowerRow),
                }
                list.splice(b, 1)
                merged = true
            }
        }
    }

    return list
}

/** The sums of the cells: the ink of any rectangle of cells is then four lookups. */
function rectangleInk(ink: Uint16Array, columns: number, rows: number): (x0: number, y0: number, x1: number, y1: number) => number {
    const stride = columns + 1
    const sums = new Uint32Array(stride * (rows + 1))
    for(let y = 0; y < rows; y++){
        let row = 0
        for(let x = 0; x < columns; x++){
            row += ink[y * columns + x]
            sums[(y + 1) * stride + x + 1] = sums[y * stride + x + 1] + row
        }
    }
    return (x0, y0, x1, y1) => sums[y1 * stride + x1] - sums[y0 * stride + x1] - sums[y1 * stride + x0] + sums[y0 * stride + x0]
}

// ------------------------------------------------------------------------------------------------- text that leans

// The slopes that are looked at (4.5, 7.5 and 10 degrees up and down; what lies between them is found too). A text that leans less than
// SLOPE_MIN is read well as it is.
export const SLOPES = [0.13, -0.13, 0.08, -0.08, 0.18, -0.18]
const SLOPE_MIN = 0.04
const SLOPE_MAX = 0.21
const SLOPE_STEP = 0.01
const SLOPE_REFINE = 4
// A leaning line is a long one: a short word says little about its slope, and is read well enough as it is
const SLOPE_MIN_ASPECT = 3.5
// The rows of the straightened line must be this much sharper than the rows of the same pixels taken level: otherwise it does not lean
const SLOPE_GAIN = 1.3
const SLOPE_RING_RATIO = 3.5
// Words of one line (the letters of a big title are further apart than the gaps that are closed for every text)
const SLOPE_WORD_GAP = 0.9
// Letters have gaps between them: a bar or a rail does not
const SLOPE_MIN_GAPS = 4
const SLOPE_MAX_BLOCKS = 8
// Lower than this (a share of the width of the picture: 14 pixels of 1920) it is a line of the picture, not letters
const SLOPE_MIN_HEIGHT = 0.0075
// A level piece with this much of its ink inside a leaning line is a scrap of that line
const SLOPE_SCRAP = 0.55

/** The height a set of pixels takes when it is looked at with a slope (small: the pixels lie in sharp rows, big: they are smeared). */
function smear(xs: Int32Array, ys: Int32Array, slope: number, middle: number): number {
    const shift = Math.ceil(SLOPE_MAX * 2 * (middle + 1)) + 8
    let low = Infinity
    let high = -Infinity
    for(let i = 0; i < ys.length; i++){
        low = Math.min(low, ys[i])
        high = Math.max(high, ys[i])
    }
    const rows = new Uint32Array(high - low + 2 * shift + 2)
    for(let i = 0; i < xs.length; i++){
        rows[Math.round(ys[i] - slope * (xs[i] - middle)) - low + shift]++
    }
    let squares = 0
    for(let i = 0; i < rows.length; i++){
        squares += rows[i] * rows[i]
    }
    return squares === 0 ? 0 : xs.length * xs.length / squares
}

/** Where the text pixels of a mask are (there are few of them: going over the list is much faster than over the picture). */
function pixelsOf(mask: Uint8Array, count: number): Int32Array {
    const list = new Int32Array(count)
    let n = 0
    for(let i = 0; i < mask.length && n < count; i++){
        if(mask[i] === 1){
            list[n++] = i
        }
    }
    return list
}

/** The lines of text of a mask that lean with (about) this slope. */
function leaningBlocks(mask: Uint8Array, pixels: Int32Array, width: number, height: number, polarity: Polarity, slope: number): TextBlock[] {
    const middle = width / 2
    const rise = Math.ceil(Math.abs(slope) * middle / CELL) * CELL
    const columns = Math.floor(width / CELL)
    const rows = Math.floor((height + 2 * rise) / CELL)
    if(columns < 8 || rows < 4){
        return []
    }

    // The cells lean with the text: every column of the picture is moved up or down
    const ink = new Uint16Array(columns * rows)
    const down = new Int32Array(columns * CELL)
    for(let x = 0; x < down.length; x++){
        down[x] = rise - Math.round(slope * (x - middle))
    }
    for(let i = 0; i < pixels.length; i++){
        const x = pixels[i] % width
        if(x < down.length){
            const row = Math.floor(((pixels[i] - x) / width + down[x]) / CELL)
            if(row >= 0 && row < rows){
                ink[row * columns + Math.floor(x / CELL)]++
            }
        }
    }

    const found = partsOfCells(ink, columns, rows, polarity)
    const lines = found.parts.filter((part) => {
        const h = part.y1 - part.y0
        return h >= MIN_HEIGHT_CELLS && part.x1 - part.x0 >= 2 && h * CELL <= SPLIT_HEIGHT * height
    }).sort((a, b) => a.x0 - b.x0)

    // The words of a line
    const words: Part[] = []
    for(const part of lines){
        const h = part.y1 - part.y0
        const before = words.find((line) => {
            const high = Math.max(h, line.y1 - line.y0)
            const low = Math.min(h, line.y1 - line.y0)
            const gap = part.x0 - line.x1
            return low >= high * 0.6 && gap >= -1 && gap <= Math.max(GAP_CELLS + 1, high * SLOPE_WORD_GAP) && Math.min(line.y1, part.y1) - Math.max(line.y0, part.y0) >= low * 0.7
        })
        if(before === undefined){
            words.push({ ...part })
        } else {
            before.x1 = Math.max(before.x1, part.x1)
            before.y0 = Math.min(before.y0, part.y0)
            before.y1 = Math.max(before.y1, part.y1)
            before.ink += part.ink
            before.on += part.on
        }
    }

    const inkOf = rectangleInk(ink, columns, rows)
    const blocks: TextBlock[] = []
    for(const part of words){
        const w = part.x1 - part.x0
        const h = part.y1 - part.y0
        const fill = part.ink / (w * h * CELL * CELL)
        const onShare = part.on / (w * h)
        if(w < MIN_WIDTH_CELLS || w < h * SLOPE_MIN_ASPECT || w * CELL > MAX_BLOCK_WIDTH * width || fill < MIN_FILL || fill > MAX_FILL || onShare < MIN_ON_SHARE_ROW){
            continue
        }

        const pad = Math.min(6, Math.max(2, h))
        const ex0 = Math.max(0, part.x0 - pad), ey0 = Math.max(0, part.y0 - pad)
        const ex1 = Math.min(columns, part.x1 + pad), ey1 = Math.min(rows, part.y1 + pad)
        const insideInk = inkOf(part.x0, part.y0, part.x1, part.y1)
        const ringInk = inkOf(ex0, ey0, ex1, ey1) - insideInk
        const ringArea = (ex1 - ex0) * (ey1 - ey0) - w * h
        const ratio = ringArea > 0 && ringInk > 0 ? (insideInk / (w * h)) / (ringInk / ringArea) : 20
        if(ratio < SLOPE_RING_RATIO){
            continue
        }

        // The pixels of the line, and the slope that puts them into the sharpest rows
        const x0 = part.x0 * CELL
        const x1 = part.x1 * CELL
        const listX: number[] = []
        const listY: number[] = []
        for(let x = x0; x < x1; x++){
            const from = Math.max(0, part.y0 * CELL - down[x])
            const to = Math.min(height, part.y1 * CELL - down[x])
            for(let y = from; y < to; y++){
                if(mask[y * width + x] === 1){
                    listX.push(x - x0)
                    listY.push(y)
                }
            }
        }
        const xs = Int32Array.from(listX)
        const ys = Int32Array.from(listY)
        const center = (x1 - x0) / 2
        let best = slope
        let sharpest = Infinity
        for(let step = -SLOPE_REFINE; step <= SLOPE_REFINE; step++){
            const tried = slope + step * SLOPE_STEP
            const value = Math.abs(tried) > SLOPE_MAX ? Infinity : smear(xs, ys, tried, center)
            if(value < sharpest){
                best = tried
                sharpest = value
            }
        }
        if(Math.abs(best) < SLOPE_MIN || smear(xs, ys, 0, center) < sharpest * SLOPE_GAIN){
            continue
        }

        // The box of the straightened line (a few stray pixels at its edges do not count), and the gaps between its letters
        const straight: number[] = []
        const used = new Uint16Array(x1 - x0)
        for(let i = 0; i < xs.length; i++){
            straight.push(ys[i] - best * (xs[i] - center))
            used[xs[i]]++
        }
        straight.sort((a, b) => a - b)
        const top = straight[Math.floor(straight.length * 0.004)]
        const bottom = straight[Math.min(straight.length - 1, Math.ceil(straight.length * 0.996))] + 1
        let gaps = 0
        for(let x = 1; x < used.length; x++){
            if(used[x] <= 1 && used[x - 1] > 1){
                gaps++
            }
        }
        if(gaps < SLOPE_MIN_GAPS || bottom - top < SLOPE_MIN_HEIGHT * width || x1 - x0 < (bottom - top) * SLOPE_MIN_ASPECT){
            continue
        }

        const block = { x: x0 / width, y: top / height, w: (x1 - x0) / width, h: (bottom - top) / height }
        blocks.push({ ...block, slope: best, foundWith: slope, polarity, role: classify(block), plate: false, score: Math.min(ratio, 12) * Math.sqrt(part.ink), stats: { fill, ratio, onShare } })
    }
    return blocks
}

/** How much of the ink of a box lies inside a leaning line (0..1). */
function inkInside(mask: Uint8Array, width: number, height: number, box: TextBlock, line: TextBlock): number {
    const x0 = Math.max(0, Math.floor(box.x * width))
    const x1 = Math.min(width, Math.ceil((box.x + box.w) * width))
    const y0 = Math.max(0, Math.floor(box.y * height))
    const y1 = Math.min(height, Math.ceil((box.y + box.h) * height))
    const center = (line.x + line.w / 2) * width
    const margin = line.h * height * 0.15
    let all = 0
    let within = 0
    for(let x = x0; x < x1; x++){
        const lean = (line.slope ?? 0) * (x - center)
        const top = line.y * height + lean - margin
        const bottom = (line.y + line.h) * height + lean + margin
        const across = x >= line.x * width - margin && x < (line.x + line.w) * width + margin
        for(let y = y0; y < y1; y++){
            if(mask[y * width + x] === 1){
                all++
                if(across && y >= top && y < bottom){
                    within++
                }
            }
        }
    }
    return all === 0 ? 0 : within / all
}

/** The lines that lean (the best one for every place), and the level pieces without the scraps of these lines. */
function withLeaning(level: TextBlock[], masks: Array<{ mask: Uint8Array; count: number }>, width: number, height: number, polarities: Polarity[], slopes: number[], known: number, floor: number): TextBlock[] {
    const all: TextBlock[] = []
    masks.forEach((fine, index) => {
        if(fine.count === 0 || fine.count / (width * height) > MAX_INK_SHARE){
            return
        }
        const pixels = pixelsOf(fine.mask, fine.count)
        for(const slope of slopes){
            all.push(...leaningBlocks(fine.mask, pixels, width, height, polarities[index], slope))
        }
    })

    const leaning: TextBlock[] = []
    // The slopes of the texts that are followed already come first: a line that is found with another slope as well stays as it was (its box would be
    // a little different from look to look, and the text would be read again and again)
    const isNew = (block: TextBlock) => slopes.indexOf(block.foundWith ?? 0) < known ? 0 : 1
    for(const block of all.filter(item => item.score >= floor).sort((a, b) => isNew(a) - isNew(b) || b.score - a.score)){
        const same = leaning.some(other => inkInside(masks[polarities.indexOf(block.polarity)].mask, width, height, block, other) > 0.4 || overlapShare(block, other) > 0.4)
        if(!same && leaning.length < SLOPE_MAX_BLOCKS){
            leaning.push(block)
        }
    }
    if(leaning.length === 0){
        return level
    }
    return leaning.concat(level.filter((block) => {
        const mask = masks[polarities.indexOf(block.polarity)].mask
        return leaning.reduce((sum, line) => sum + inkInside(mask, width, height, block, line), 0) < SLOPE_SCRAP
    }))
}

/**
 * Finds the places in a picture that look like text. `data` is the picture (RGBA), `polarities` says which kinds
 * of text to look for (light on dark, dark on light).
 */
export function findTextBlocks(data: Uint8ClampedArray, width: number, height: number, polarities: Polarity[], limit = MAX_BLOCKS): TextBlock[] {
    return analyseScreen(data, width, height, polarities, limit).blocks
}

/**
 * The same, and the text pixels (one mask per polarity) that the blocks were found in: they tell later whether a block has changed.
 * `slopes`: the lines that lean this much are looked for too (see SLOPES); the first `known` of them are the slopes of texts that are followed already.
 */
export function analyseScreen(data: Uint8ClampedArray, width: number, height: number, polarities: Polarity[], limit = MAX_BLOCKS, slopes: number[] = [], known = 0): { blocks: TextBlock[]; masks: Array<{ mask: Uint8Array; count: number }> } {
    const masks = inkMasks(data, width, height, polarities)
    const rows = Math.floor(height / CELL)
    const blocks: TextBlock[] = []

    masks.forEach((fine, index) => {
        if(fine.count === 0 || fine.count / (width * height) > MAX_INK_SHARE){
            return
        }

        const found = partsOfMask(fine.mask, width, height, polarities[index])
        if(found.parts.length === 0){
            return
        }

        // Rows of letters (not yet the blocks they make up); a part that is tall enough to be several rows is cut into them first
        const candidates = found.parts
            .flatMap(part => (part.y1 - part.y0) * CELL > SPLIT_HEIGHT * height ? splitRows(part, found.ink, found.columns) : [part])
            .flatMap(part => (part.x1 - part.x0) * CELL > SPLIT_WIDTH * width ? splitColumns(part, found.ink, found.columns) : [part])
        const lines = candidates.filter((part) => {
            const w = part.x1 - part.x0
            const h = part.y1 - part.y0
            return h >= MIN_HEIGHT_CELLS && w >= MIN_WIDTH_CELLS && w >= h && h * CELL <= MAX_BLOCK_HEIGHT * height
        })

        const { ink, columns } = found
        const inkOf = rectangleInk(ink, columns, rows)

        for(const part of mergeLines(lines.map(line => ({ ...line, row: rowHeight(line, ink, columns) })), rows)){
            const w = part.x1 - part.x0
            const h = part.y1 - part.y0
            const fill = part.ink / (w * h * CELL * CELL)

            if(h < MIN_HEIGHT_CELLS || w < MIN_WIDTH_CELLS || fill < MIN_FILL || fill > MAX_FILL || h * CELL > MAX_BLOCK_HEIGHT * height || w * CELL > MAX_BLOCK_WIDTH * width){
                continue
            }

            // A single row is much wider than tall (a column of single words is a block of rows)
            const single = h * CELL <= 0.09 * height
            if(single && w < h * MIN_ASPECT){
                continue
            }

            // More ink inside than around it
            const pad = Math.min(6, Math.max(2, h))
            const ex0 = Math.max(0, part.x0 - pad), ey0 = Math.max(0, part.y0 - pad)
            const ex1 = Math.min(columns, part.x1 + pad), ey1 = Math.min(rows, part.y1 + pad)
            const insideArea = w * h
            const ringArea = (ex1 - ex0) * (ey1 - ey0) - insideArea
            const insideInk = inkOf(part.x0, part.y0, part.x1, part.y1)
            const ringInk = inkOf(ex0, ey0, ex1, ey1) - insideInk
            const ratio = ringArea > 0 && ringInk > 0 ? (insideInk / insideArea) / (ringInk / ringArea) : 20
            const onShare = part.on / (w * h)
            // A text that stands out a lot from its surroundings may be thin (a line with wide spaces between the words)
            const minOn = (single ? MIN_ON_SHARE_ROW : MIN_ON_SHARE_BLOCK) * (ratio >= STRONG_RATIO ? 0.6 : 1)
            // A row of letters on a busy panel (a striped button, an icon next to it) has ink around it too: when most of its cells
            // are ink, a smaller difference to the ring is enough
            const need = w < SMALL_WIDTH_CELLS ? SMALL_RING_RATIO : RING_RATIO
            const busy = ratio < need && onShare >= BUSY_ON_SHARE && ratio >= BUSY_RATIO
            if((ratio < need && !busy) || onShare < minOn){
                continue
            }

            const block = {
                x: part.x0 * CELL / width,
                y: part.y0 * CELL / height,
                w: w * CELL / width,
                h: h * CELL / height,
            }
            const textBox = { x0: part.x0 * CELL, y0: part.y0 * CELL, x1: part.x1 * CELL, y1: part.y1 * CELL }
            const plate = hasPlate(data, fine.mask, width, height, textBox)
            const found = plate ? findPanel(data, fine.mask, width, height, textBox) : null
            const panel = found === null ? undefined : { x: found.x0 / width, y: found.y0 / height, w: (found.x1 - found.x0) / width, h: (found.y1 - found.y0) / height }
            blocks.push({ ...block, ...(panel === undefined ? {} : { panel }), polarity: part.polarity, role: classify(block), plate, score: Math.min(busy ? Math.max(ratio, BUSY_SCORE_RATIO) : ratio, 12) * Math.sqrt(part.ink) * (plate ? 1.5 : 1), stats: { fill, ratio, onShare } })
        }
    })

    // The same place found as light and as dark text (an outline): keep the bigger one
    const kept: TextBlock[] = []
    // (a small block inside a much bigger one is not the same text: a row of letters on a big button, which is a "block" of its own)
    for(const block of blocks.sort((a, b) => b.w * b.h - a.w * a.h)){
        if(!kept.some(other => overlapShare(block, other) > 0.6 && other.w * other.h < block.w * block.h * SAME_PLACE_AREA)){
            kept.push(block)
        }
    }

    // The ones that look most like text first; the faintest are noise (more of it shows up in a sharper picture)
    const floor = MIN_SCORE_PER_PIXEL * width
    const good = kept.filter(block => block.score >= floor)
    const blocksFound = slopes.length === 0 ? good : withLeaning(good, masks, width, height, polarities, slopes, known, floor)
    return { blocks: blocksFound.sort((a, b) => b.score - a.score).slice(0, limit), masks }
}
