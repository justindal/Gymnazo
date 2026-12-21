#if canImport(CoreGraphics)
    import CoreGraphics

    /// Draws ``DroneSnapshot`` for both image frames and ``DroneView``.
    enum DroneRenderer {
        static let frameSize = CGSize(width: 500, height: 500)

        static func image(snapshot: DroneSnapshot) -> CGImage? {
            FrameCanvas.image(
                width: Int(frameSize.width),
                height: Int(frameSize.height),
                origin: .topLeft
            ) { canvas in
                draw(snapshot, on: canvas)
            }
        }

        static func draw(_ snapshot: DroneSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            let half = CGFloat(snapshot.arenaHalfWidth)
            let scale = size.width / (half * 2)
            func point(_ x: Double, _ y: Double) -> CGPoint {
                CGPoint(x: (CGFloat(x) + half) * scale, y: (half - CGFloat(y)) * scale)
            }

            canvas.fill(CGRect(origin: .zero, size: size), FrameColor(235, 243, 250))
            for index in 1..<8 {
                let offset = CGFloat(index) * size.width / 8
                let grid = FrameColor(208, 221, 233)
                canvas.line(
                    from: CGPoint(x: offset, y: 0), to: CGPoint(x: offset, y: size.height), grid)
                canvas.line(
                    from: CGPoint(x: 0, y: offset), to: CGPoint(x: size.width, y: offset), grid)
            }

            let target = point(snapshot.targetX, snapshot.targetY)
            let targetColor = FrameColor(222, 74, 74)
            canvas.stroke(circle: target, radius: 16, targetColor, width: 3)
            canvas.fill(circle: target, radius: 5, targetColor)

            let center = point(snapshot.x, snapshot.y)
            // The frame's y axis points down, so a counterclockwise tilt turns the other way.
            func body(_ x: CGFloat, _ y: CGFloat) -> CGPoint {
                CGPoint(x: x, y: y).rotated(by: -CGFloat(snapshot.angle)).offset(center.x, center.y)
            }

            let arm = CGFloat(DroneModel.armLength) * scale
            let frameColor = FrameColor(52, 62, 80)
            for (side, command) in [(-arm, snapshot.leftCommand), (arm, snapshot.rightCommand)] {
                let flame = 12 + 10 * CGFloat(command)
                canvas.fill(
                    polygon: [body(side - 5, 4), body(side + 5, 4), body(side, 4 + flame)],
                    FrameColor(245, 160, 60)
                )
                canvas.line(from: body(side, 0), to: body(side, -11), frameColor, width: 4)
                canvas.line(
                    from: body(side - 16, -11),
                    to: body(side + 16, -11),
                    FrameColor(110, 124, 148),
                    width: 4,
                    cap: .round
                )
            }
            canvas.line(from: body(-arm, 0), to: body(arm, 0), frameColor, width: 6, cap: .round)
            canvas.fill(
                polygon: [body(-11, -7), body(11, -7), body(11, 7), body(-11, 7)],
                FrameColor(45, 108, 223)
            )
        }
    }
#endif

#if canImport(SwiftUI)
    import SwiftUI

    /// A scalable SwiftUI renderer for ``DroneSnapshot``.
    public struct DroneView: View {
        public let snapshot: DroneSnapshot

        /// Creates a renderer for an immutable environment snapshot.
        public init(snapshot: DroneSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            let frame = DroneRenderer.frameSize
            Canvas { context, size in
                context.scaleBy(x: size.width / frame.width, y: size.height / frame.height)
                context.withCGContext { cgContext in
                    DroneRenderer.draw(
                        snapshot,
                        on: FrameCanvas(context: cgContext, size: frame, origin: .topLeft)
                    )
                }
            }
            .aspectRatio(1, contentMode: .fit)
            .accessibilityLabel("Drone environment")
        }
    }
#endif
