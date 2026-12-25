import Foundation

#if canImport(SwiftUI)
    import SwiftUI

    /// A SwiftUI view that draws a 2048 board.
    public struct TwentyFortyEightView: View {
        /// The board to draw.
        public let snapshot: TwentyFortyEightSnapshot

        /// Creates a view of `snapshot`.
        public init(snapshot: TwentyFortyEightSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            PosterCanvas(size: Poster.square) { canvas in
                Poster.draw(twentyFortyEight: snapshot, on: canvas)
            }
            .accessibilityLabel(
                "2048 environment, score \(snapshot.score), highest tile \(snapshot.maxTile)"
            )
        }
    }
#endif

#if canImport(CoreGraphics)
    import CoreGraphics

    enum TwentyFortyEightImageRenderer {
        static func image(snapshot: TwentyFortyEightSnapshot) -> CGImage? {
            ArcadeImageRenderer.image(width: 600, height: 600) { context, size in
                context.setFillColor(CGColor(red: 0.93, green: 0.88, blue: 0.78, alpha: 1))
                context.fill(CGRect(origin: .zero, size: size))

                let boardSize = TwentyFortyEightModel.boardSize
                let boardWidth = size.width * 0.9
                let origin = CGPoint(x: size.width * 0.05, y: size.height * 0.08)
                let spacing = boardWidth * 0.025
                let tileSize = (boardWidth - spacing * CGFloat(boardSize + 1)) / CGFloat(boardSize)
                let boardFrame = CGRect(
                    x: origin.x,
                    y: origin.y,
                    width: boardWidth,
                    height: boardWidth
                )

                context.setFillColor(CGColor(red: 0.70, green: 0.63, blue: 0.54, alpha: 1))
                context.fill(boardFrame)

                for row in 0..<boardSize {
                    for column in 0..<boardSize {
                        let tileIndex = row * boardSize + column
                        let value = tileIndex < snapshot.tiles.count ? snapshot.tiles[tileIndex] : 0
                        let rect = CGRect(
                            x: boardFrame.minX + spacing + CGFloat(column) * (tileSize + spacing),
                            y: boardFrame.minY + spacing + CGFloat(row) * (tileSize + spacing),
                            width: tileSize,
                            height: tileSize
                        )
                        context.setFillColor(tileColor(for: value))
                        context.fill(rect)
                    }
                }

                if snapshot.isGameOver {
                    context.setFillColor(CGColor(gray: 1, alpha: 0.72))
                    context.fill(boardFrame)
                }
            }
        }

        private static func tileColor(for value: Int) -> CGColor {
            switch value {
            case 0: CGColor(red: 0.80, green: 0.75, blue: 0.67, alpha: 1)
            case 2: CGColor(red: 0.93, green: 0.89, blue: 0.82, alpha: 1)
            case 4: CGColor(red: 0.93, green: 0.87, blue: 0.73, alpha: 1)
            case 8: CGColor(red: 0.95, green: 0.68, blue: 0.38, alpha: 1)
            case 16: CGColor(red: 0.95, green: 0.57, blue: 0.32, alpha: 1)
            case 32: CGColor(red: 0.95, green: 0.42, blue: 0.27, alpha: 1)
            case 64: CGColor(red: 0.92, green: 0.26, blue: 0.16, alpha: 1)
            case 128: CGColor(red: 0.91, green: 0.78, blue: 0.39, alpha: 1)
            case 256: CGColor(red: 0.91, green: 0.76, blue: 0.29, alpha: 1)
            case 512: CGColor(red: 0.90, green: 0.70, blue: 0.20, alpha: 1)
            case 1024: CGColor(red: 0.86, green: 0.60, blue: 0.12, alpha: 1)
            default: CGColor(red: 0.78, green: 0.48, blue: 0.08, alpha: 1)
            }
        }
    }
#endif
