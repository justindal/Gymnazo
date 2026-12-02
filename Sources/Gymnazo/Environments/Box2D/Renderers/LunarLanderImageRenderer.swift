#if canImport(CoreGraphics)
    import CoreGraphics
    import Foundation

    /// `rgb_array` frames for LunarLander, following Gymnasium's 600×400 pygame renderer.
    enum LunarLanderImageRenderer {
        private static let scale: CGFloat = 30
        private static let width = 600
        private static let height = 400
        private static let landerPoly: [CGPoint] = [
            CGPoint(x: -14, y: 17), CGPoint(x: -17, y: 0), CGPoint(x: -17, y: -10),
            CGPoint(x: 17, y: -10), CGPoint(x: 17, y: 0), CGPoint(x: 14, y: 17),
        ]
        private static let legHalfWidth: CGFloat = 2
        private static let legHalfHeight: CGFloat = 8
        private static let bodyFill = FrameColor(128, 102, 230)
        private static let bodyOutline = FrameColor(77, 77, 128)

        static func image(snapshot: LunarLanderSnapshot) -> CGImage? {
            FrameCanvas.image(width: width, height: height, origin: .bottomLeft) { canvas in
                drawSky(snapshot, on: canvas)
                drawFlames(snapshot, on: canvas)
                drawLegs(snapshot, on: canvas)
                drawBody(snapshot, on: canvas)
                drawFlags(snapshot, on: canvas)
            }
        }

        private static func drawSky(_ snapshot: LunarLanderSnapshot, on canvas: FrameCanvas) {
            let count = min(snapshot.terrainX.count, snapshot.terrainY.count)
            guard count > 1 else { return }
            let top = CGFloat(height)
            for index in 0..<(count - 1) {
                let x1 = CGFloat(snapshot.terrainX[index]) * scale
                let y1 = CGFloat(snapshot.terrainY[index]) * scale
                let x2 = CGFloat(snapshot.terrainX[index + 1]) * scale
                let y2 = CGFloat(snapshot.terrainY[index + 1]) * scale
                canvas.fill(
                    polygon: [
                        CGPoint(x: x1, y: y1), CGPoint(x: x2, y: y2),
                        CGPoint(x: x2, y: top), CGPoint(x: x1, y: top),
                    ],
                    .black
                )
            }
        }

        private static func drawBody(_ snapshot: LunarLanderSnapshot, on canvas: FrameCanvas) {
            let center = CGPoint(x: CGFloat(snapshot.x) * scale, y: CGFloat(snapshot.y) * scale)
            let angle = CGFloat(snapshot.angle)
            let points = landerPoly.map { $0.rotated(by: angle).offset(center.x, center.y) }
            canvas.fill(polygon: points, bodyFill)
            canvas.stroke(polygon: points, bodyOutline)
        }

        private static func drawLegs(_ snapshot: LunarLanderSnapshot, on canvas: FrameCanvas) {
            let legs = [
                (snapshot.leftLegX, snapshot.leftLegY, snapshot.leftLegAngle),
                (snapshot.rightLegX, snapshot.rightLegY, snapshot.rightLegAngle),
            ]
            for (x, y, angle) in legs {
                let center = CGPoint(x: CGFloat(x) * scale, y: CGFloat(y) * scale)
                let points = [
                    CGPoint(x: -legHalfWidth, y: -legHalfHeight),
                    CGPoint(x: -legHalfWidth, y: legHalfHeight),
                    CGPoint(x: legHalfWidth, y: legHalfHeight),
                    CGPoint(x: legHalfWidth, y: -legHalfHeight),
                ].map { $0.rotated(by: CGFloat(angle)).offset(center.x, center.y) }
                canvas.fill(polygon: points, bodyFill)
                canvas.stroke(polygon: points, bodyOutline)
            }
        }

        /// Gymnasium renders exhaust as short-lived particles; a flame polygon keeps the
        /// frame deterministic while still showing which engines fired.
        private static func drawFlames(_ snapshot: LunarLanderSnapshot, on canvas: FrameCanvas) {
            guard !snapshot.gameOver else { return }
            let center = CGPoint(x: CGFloat(snapshot.x) * scale, y: CGFloat(snapshot.y) * scale)
            let angle = CGFloat(snapshot.angle)
            let flame = FrameColor(255, 140, 30)

            let main = CGFloat(min(max(snapshot.mainEnginePower, 0), 1))
            if main > 0 {
                let length = 8 + 22 * main
                let points = [
                    CGPoint(x: -6, y: -10), CGPoint(x: 6, y: -10), CGPoint(x: 0, y: -10 - length),
                ].map { $0.rotated(by: angle).offset(center.x, center.y) }
                canvas.fill(polygon: points, flame)
            }

            let side = CGFloat(min(max(snapshot.sideEnginePower, -1), 1))
            if side != 0 {
                let direction: CGFloat = side > 0 ? -1 : 1
                let length = 6 + 12 * abs(side)
                let x = direction * 17
                let points = [
                    CGPoint(x: x, y: 4), CGPoint(x: x, y: 10),
                    CGPoint(x: x + direction * length, y: 7),
                ].map { $0.rotated(by: angle).offset(center.x, center.y) }
                canvas.fill(polygon: points, flame)
            }
        }

        private static func drawFlags(_ snapshot: LunarLanderSnapshot, on canvas: FrameCanvas) {
            let flagY1 = CGFloat(snapshot.helipadY) * scale
            let flagY2 = flagY1 + 50
            for helipadX in [snapshot.helipadX1, snapshot.helipadX2] {
                let x = CGFloat(helipadX) * scale
                canvas.line(from: CGPoint(x: x, y: flagY1), to: CGPoint(x: x, y: flagY2), .white)
                canvas.fill(
                    polygon: [
                        CGPoint(x: x, y: flagY2),
                        CGPoint(x: x, y: flagY2 - 10),
                        CGPoint(x: x + 25, y: flagY2 - 5),
                    ],
                    FrameColor(204, 204, 0)
                )
            }
        }
    }
#endif
