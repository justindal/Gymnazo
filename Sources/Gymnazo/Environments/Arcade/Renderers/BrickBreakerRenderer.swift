#if canImport(CoreGraphics)
    import CoreGraphics

    /// Draws ``BrickBreakerSnapshot`` for both image frames and ``BrickBreakerView``.
    enum BrickBreakerRenderer {
        static let frameSize = CGSize(width: 600, height: 400)

        private static let rowColors = [
            FrameColor(232, 86, 86), FrameColor(240, 150, 70), FrameColor(238, 200, 80),
            FrameColor(96, 190, 120), FrameColor(84, 150, 230),
        ]

        static func image(snapshot: BrickBreakerSnapshot) -> CGImage? {
            FrameCanvas.image(
                width: Int(frameSize.width),
                height: Int(frameSize.height),
                origin: .topLeft
            ) { canvas in
                draw(snapshot, on: canvas)
            }
        }

        static func draw(_ snapshot: BrickBreakerSnapshot, on canvas: FrameCanvas) {
            let size = canvas.size
            canvas.fill(CGRect(origin: .zero, size: size), FrameColor(20, 24, 38))

            let brickWidth = size.width / CGFloat(snapshot.brickColumns)
            let brickHeight = size.height * CGFloat(BrickBreakerModel.brickHeight)
            let brickTop = size.height * CGFloat(BrickBreakerModel.brickTop)
            for (index, stands) in snapshot.bricks.enumerated() where stands {
                let row = index / snapshot.brickColumns
                let column = index % snapshot.brickColumns
                let rect = CGRect(
                    x: CGFloat(column) * brickWidth,
                    y: brickTop + CGFloat(row) * brickHeight,
                    width: brickWidth,
                    height: brickHeight
                ).insetBy(dx: 2, dy: 2)
                canvas.fill(roundedRect: rect, radius: 3, rowColors[row % rowColors.count])
            }

            let radius = size.height * CGFloat(BrickBreakerModel.ballRadius)
            let paddleWidth = size.width * CGFloat(BrickBreakerModel.paddleWidth)
            let paddle = CGRect(
                x: CGFloat(snapshot.paddleX) * size.width - paddleWidth / 2,
                y: CGFloat(BrickBreakerModel.paddleY) * size.height + radius,
                width: paddleWidth,
                height: 9
            )
            canvas.fill(roundedRect: paddle, radius: 4.5, FrameColor(214, 222, 240))
            canvas.fill(
                circle: CGPoint(
                    x: CGFloat(snapshot.ballX) * size.width,
                    y: CGFloat(snapshot.ballY) * size.height
                ),
                radius: radius,
                .white
            )
            canvas.text(
                "Score: \(snapshot.score)",
                centeredAt: CGPoint(x: 48, y: 18),
                size: 15,
                .white,
                bold: true
            )
        }
    }
#endif

#if canImport(SwiftUI)
    import SwiftUI

    /// A scalable SwiftUI renderer for ``BrickBreakerSnapshot``.
    public struct BrickBreakerView: View {
        public let snapshot: BrickBreakerSnapshot

        /// Creates a renderer for an immutable environment snapshot.
        public init(snapshot: BrickBreakerSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            let frame = BrickBreakerRenderer.frameSize
            Canvas { context, size in
                context.scaleBy(x: size.width / frame.width, y: size.height / frame.height)
                context.withCGContext { cgContext in
                    BrickBreakerRenderer.draw(
                        snapshot,
                        on: FrameCanvas(context: cgContext, size: frame, origin: .topLeft)
                    )
                }
            }
            .aspectRatio(frame.width / frame.height, contentMode: .fit)
            .accessibilityLabel("Brick Breaker environment, score \(snapshot.score)")
        }
    }
#endif
