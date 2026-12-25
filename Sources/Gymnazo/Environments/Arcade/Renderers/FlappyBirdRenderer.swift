#if canImport(SwiftUI)
    import SwiftUI

    /// A scalable SwiftUI renderer for ``FlappyBirdSnapshot``.
    public struct FlappyBirdView: View {
        /// The scene to draw.
        public let snapshot: FlappyBirdSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: FlappyBirdSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            PosterCanvas(size: Poster.wide) { canvas in
                Poster.draw(flappyBird: snapshot, on: canvas)
            }
            .accessibilityLabel("Flappy Bird environment, score \(snapshot.score)")
        }
    }
#endif

#if canImport(CoreGraphics)
    import CoreGraphics

    enum FlappyBirdImageRenderer {
        static func image(snapshot: FlappyBirdSnapshot) -> CGImage? {
            ArcadeImageRenderer.image { context, size in
                context.setFillColor(
                    CGColor(red: 0.48, green: 0.78, blue: 0.9, alpha: 1)
                )
                context.fill(CGRect(origin: .zero, size: size))

                context.setFillColor(
                    CGColor(red: 0.18, green: 0.65, blue: 0.22, alpha: 1)
                )
                for pipe in snapshot.pipes {
                    let x = CGFloat(pipe.x - FlappyBirdModel.pipeWidth / 2) * size.width
                    let width = CGFloat(FlappyBirdModel.pipeWidth) * size.width
                    let gapBottom = CGFloat(pipe.gapY - FlappyBirdModel.gapHeight / 2)
                    let gapTop = CGFloat(pipe.gapY + FlappyBirdModel.gapHeight / 2)
                    context.fill(
                        CGRect(x: x, y: 0, width: width, height: gapBottom * size.height)
                    )
                    context.fill(
                        CGRect(
                            x: x,
                            y: gapTop * size.height,
                            width: width,
                            height: (1 - gapTop) * size.height
                        )
                    )
                }

                let birdSize = CGSize(
                    width: CGFloat(FlappyBirdModel.birdWidth) * size.width,
                    height: CGFloat(FlappyBirdModel.birdHeight) * size.height
                )
                let birdOrigin = CGPoint(
                    x: CGFloat(FlappyBirdModel.birdX) * size.width - birdSize.width / 2,
                    y: CGFloat(snapshot.birdY) * size.height - birdSize.height / 2
                )
                context.setFillColor(
                    CGColor(red: 1, green: 0.82, blue: 0.08, alpha: 1)
                )
                context.fillEllipse(in: CGRect(origin: birdOrigin, size: birdSize))
            }
        }
    }
#endif
