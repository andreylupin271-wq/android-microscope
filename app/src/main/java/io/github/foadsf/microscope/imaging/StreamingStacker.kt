package io.github.foadsf.microscope.imaging

import java.util.concurrent.atomic.AtomicInteger
import kotlin.math.min

/**
 * Streaming Laplacian-pyramid focus stacker: processes frames one by one as they arrive from the
 * camera, keeping only the previous frame in memory so 100+ full-resolution frames fit in RAM.
 */
class StreamingStacker(
    private val width: Int,
    private val height: Int,
    private val totalFrames: Int,
) {
    private val tilesX = (width + CORE - 1) / CORE
    private val tilesY = (height + CORE - 1) / CORE
    private val totalTiles = tilesX * tilesY
    private val ce = EXT / 2

    private val tiles = Array(totalTiles) { TileAcc() }
    private var prevLuma: List<Plane>? = null
    private var currentWarp: Affine = Affine.IDENTITY
    private var frameCount = 0

    private class TileAcc {
        var num: List<FloatArray>? = null
        var den: List<FloatArray>? = null
        var shapes: List<Plane>? = null
        var top: FloatArray? = null
        val cu = FloatArray((EXT / 2) * (EXT / 2))
        val cv = FloatArray((EXT / 2) * (EXT / 2))
        val cwt = FloatArray((EXT / 2) * (EXT / 2))
    }

    @Synchronized
    fun addFrame(frame: YuvFrame) {
        val luma = Aligner.pyramid(frame.lumaPlane())
        val prev = prevLuma
        if (prev != null) {
            val step = Aligner.align(prev, luma)
            currentWarp = step.compose(currentWarp)
        }
        prevLuma = luma
        val m = currentWarp

        parallelFor(totalTiles) { t ->
            val x0 = (t % tilesX) * CORE - MARGIN
            val y0 = (t / tilesX) * CORE - MARGIN
            val acc = tiles[t]
            val warped = Plane(EXT, EXT)
            for (j in 0 until EXT) {
                val qy = (y0 + j).toDouble()
                for (i in 0 until EXT) {
                    val qx = (x0 + i).toDouble()
                    warped.data[j * EXT + i] = bilinearU8(
                        frame.y, frame.width, frame.height,
                        m.mapX(qx, qy).toFloat(), m.mapY(qx, qy).toFloat(),
                    )
                }
            }
            val lp = laplacianPyramid(warped, LEVELS)
            if (acc.num == null) {
                acc.shapes = lp
                acc.num = lp.dropLast(1).map { FloatArray(it.data.size) }
                acc.den = lp.dropLast(1).map { FloatArray(it.data.size) }
                acc.top = FloatArray(lp.last().data.size)
            }
            for (k in 0 until lp.size - 1) {
                val band = lp[k]
                val sq = Plane(band.width, band.height, FloatArray(band.data.size) { band.data[it] * band.data[it] })
                val energy = blur(sq).data
                val n = acc.num!![k]
                val d = acc.den!![k]
                val weights = if (k == 1) FloatArray(energy.size) else null
                for (i in energy.indices) {
                    val e = energy[i] + EPS
                    val wt = e * e * e
                    n[i] += wt * band.data[i]
                    d[i] += wt
                    if (weights != null) weights[i] = wt
                }
                if (weights != null) {
                    for (cj in 0 until ce) {
                        val qy = (y0 + 2 * cj + 0.5)
                        for (ci in 0 until ce) {
                            val qx = (x0 + 2 * ci + 0.5)
                            val px = m.mapX(qx, qy).toFloat()
                            val py = m.mapY(qx, qy).toFloat()
                            val ux = (px + 0.5f) / 2f - 0.5f
                            val uy = (py + 0.5f) / 2f - 0.5f
                            val idx = cj * ce + ci
                            val wt = weights[idx]
                            acc.cu[idx] += wt * bilinearU8(frame.u, frame.chromaWidth, frame.chromaHeight, ux, uy)
                            acc.cv[idx] += wt * bilinearU8(frame.v, frame.chromaWidth, frame.chromaHeight, ux, uy)
                            acc.cwt[idx] += wt
                        }
                    }
                }
            }
            val last = lp.last().data
            val tp = acc.top!!
            for (i in last.indices) tp[i] += last[i]
        }
        frameCount++
    }

    @Synchronized
    fun finish(progress: (Float) -> Unit = {}): RgbImage {
        require(frameCount > 0) { "No frames accumulated" }
        val outY = Plane(width, height)
        val outU = Plane(width / 2, height / 2)
        val outV = Plane(width / 2, height / 2)
        val done = AtomicInteger()
        val count = frameCount.toFloat()

        parallelFor(totalTiles) { t ->
            val x0 = (t % tilesX) * CORE - MARGIN
            val y0 = (t / tilesX) * CORE - MARGIN
            val acc = tiles[t]
            val bands = ArrayList<Plane>(LEVELS)
            for (k in 0 until acc.num!!.size) {
                val shape = acc.shapes!![k]
                val n = acc.num!![k]
                val d = acc.den!![k]
                bands.add(Plane(shape.width, shape.height, FloatArray(n.size) { if (d[it] > 0f) n[it] / d[it] else 0f }))
            }
            val residual = acc.shapes!!.last()
            bands.add(Plane(residual.width, residual.height, FloatArray(residual.data.size) { acc.top!![it] / count }))
            val fused = collapse(bands)

            val ox0 = x0 + MARGIN
            val oy0 = y0 + MARGIN
            for (j in 0 until min(CORE, height - oy0)) {
                for (i in 0 until min(CORE, width - ox0)) {
                    val v = fused.data[(j + MARGIN) * EXT + i + MARGIN]
                    outY.data[(oy0 + j) * width + ox0 + i] = if (v < 0f) 0f else if (v > 255f) 255f else v
                }
            }
            val cwOut = outU.width
            val chOut = outU.height
            val cm = MARGIN / 2
            for (j in 0 until min(CORE / 2, chOut - oy0 / 2)) {
                for (i in 0 until min(CORE / 2, cwOut - ox0 / 2)) {
                    val idx = (j + cm) * ce + i + cm
                    val o = (oy0 / 2 + j) * cwOut + ox0 / 2 + i
                    outU.data[o] = acc.cu[idx] / acc.cwt[idx]
                    outV.data[o] = acc.cv[idx] / acc.cwt[idx]
                }
            }
            progress(0.95f * done.incrementAndGet() / totalTiles)
        }
        val rgb = toRgb(outY, outU, outV)
        progress(1f)
        return rgb
    }

    companion object {
        private const val LEVELS = 5
        private const val CORE = 512
        private const val MARGIN = 64
        private const val EXT = CORE + 2 * MARGIN
        private const val EPS = 1e-2f
    }
}
