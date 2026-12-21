#if canImport(CoreGraphics)
    import CoreGraphics

    /// Draws ``KeyDoorSnapshot`` for both image frames and ``KeyDoorView``.
    enum KeyDoorRenderer {
        static let cellSize: CGFloat = 50
        static let margin: CGFloat = 20

        static func frameSize(for snapshot: KeyDoorSnapshot) -> CGSize {
            let side = CGFloat(snapshot.size) * cellSize + margin * 2
            return CGSize(width: side, height: side)
        }

        static func image(snapshot: KeyDoorSnapshot) -> CGImage? {
            let size = frameSize(for: snapshot)
            return FrameCanvas.image(
                width: Int(size.width),
                height: Int(size.height),
                origin: .topLeft
            ) { canvas in
                draw(snapshot, on: canvas)
            }
        }

        static func draw(_ snapshot: KeyDoorSnapshot, on canvas: FrameCanvas) {
            canvas.fill(CGRect(origin: .zero, size: canvas.size), FrameColor(38, 42, 54))

            for row in 0..<snapshot.size {
                for column in 0..<snapshot.size {
                    let cell = KeyDoorCell(row: row, column: column)
                    let floor =
                        (row + column) % 2 == 0
                        ? FrameColor(226, 220, 204) : FrameColor(214, 207, 189)
                    canvas.fill(rect(for: cell), snapshot.isWall(cell) ? FrameColor(84, 92, 114) : floor)
                }
            }

            drawGoal(at: center(of: snapshot.goal), on: canvas)
            drawDoor(in: rect(for: snapshot.door), isOpen: snapshot.hasKey, on: canvas)
            if !snapshot.hasKey {
                drawKey(at: center(of: snapshot.key), scale: 1, on: canvas)
            }

            let player = center(of: snapshot.player)
            canvas.fill(circle: player, radius: 16, FrameColor(45, 108, 223))
            canvas.stroke(circle: player, radius: 16, .white, width: 2)
            if snapshot.hasKey {
                drawKey(at: player, scale: 0.6, on: canvas)
            }
        }

        private static func rect(for cell: KeyDoorCell) -> CGRect {
            CGRect(
                x: margin + CGFloat(cell.column) * cellSize,
                y: margin + CGFloat(cell.row) * cellSize,
                width: cellSize,
                height: cellSize
            )
        }

        private static func center(of cell: KeyDoorCell) -> CGPoint {
            let rect = rect(for: cell)
            return CGPoint(x: rect.midX, y: rect.midY)
        }

        private static func drawGoal(at center: CGPoint, on canvas: FrameCanvas) {
            let pole = center.offset(-8, 0)
            canvas.line(
                from: pole.offset(0, -16),
                to: pole.offset(0, 16),
                FrameColor(70, 70, 70),
                width: 3
            )
            canvas.fill(
                polygon: [pole.offset(0, -16), pole.offset(22, -8), pole.offset(0, 0)],
                FrameColor(46, 160, 87)
            )
        }

        private static func drawDoor(in rect: CGRect, isOpen: Bool, on canvas: FrameCanvas) {
            let wood = FrameColor(150, 92, 48)
            guard !isOpen else {
                canvas.fill(CGRect(x: rect.minX, y: rect.minY, width: rect.width, height: 8), wood)
                return
            }
            canvas.fill(rect, wood)
            canvas.stroke(rect.insetBy(dx: 5, dy: 5), FrameColor(108, 62, 30), width: 2)
            canvas.fill(
                circle: CGPoint(x: rect.midX, y: rect.midY),
                radius: 5,
                FrameColor(236, 190, 62)
            )
        }

        private static func drawKey(at center: CGPoint, scale: CGFloat, on canvas: FrameCanvas) {
            let gold = FrameColor(228, 170, 32)
            let width = 4 * scale
            canvas.stroke(circle: center.offset(-8 * scale, 0), radius: 6 * scale, gold, width: width)
            canvas.line(
                from: center.offset(-2 * scale, 0),
                to: center.offset(15 * scale, 0),
                gold,
                width: width
            )
            for tooth in [CGFloat(8), 13] {
                canvas.line(
                    from: center.offset(tooth * scale, 0),
                    to: center.offset(tooth * scale, 7 * scale),
                    gold,
                    width: width
                )
            }
        }
    }
#endif

#if canImport(SwiftUI)
    import SwiftUI

    /// A SwiftUI renderer for ``KeyDoorSnapshot``.
    public struct KeyDoorView: View {
        public let snapshot: KeyDoorSnapshot

        /// Creates a renderer for an immutable environment snapshot.
        public init(snapshot: KeyDoorSnapshot) {
            self.snapshot = snapshot
        }

        public var body: some View {
            let frame = KeyDoorRenderer.frameSize(for: snapshot)
            Canvas { context, size in
                context.scaleBy(x: size.width / frame.width, y: size.height / frame.height)
                context.withCGContext { cgContext in
                    KeyDoorRenderer.draw(
                        snapshot,
                        on: FrameCanvas(context: cgContext, size: frame, origin: .topLeft)
                    )
                }
            }
            .aspectRatio(1, contentMode: .fit)
            .accessibilityLabel(
                snapshot.hasKey
                    ? "Key and Door environment, key collected"
                    : "Key and Door environment, key not collected"
            )
        }
    }
#endif
