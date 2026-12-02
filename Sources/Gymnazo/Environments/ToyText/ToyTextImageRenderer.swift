#if canImport(SwiftUI) && canImport(CoreGraphics)
    import CoreGraphics
    import Foundation

    /// CoreGraphics drawing for the toy-text environments.
    ///
    /// The same drawing code backs both `rgb_array` frames and the SwiftUI canvas
    /// views (through `GraphicsContext.withCGContext`), so both render paths match.
    /// All coordinates use a top-left origin.
    enum ToyTextImageRenderer {
        // MARK: Frame sizes

        static func frozenLakeSize(rows: Int, cols: Int) -> CGSize {
            CGSize(width: min(64 * cols, 512), height: min(64 * rows, 512))
        }

        static let cliffWalkingSize = CGSize(width: 12 * 50 + 40, height: 4 * 50 + 40)
        static let taxiSize = CGSize(width: 5 * 60 + 40, height: 5 * 60 + 60)
        static let blackjackSize = CGSize(width: 600, height: 500)

        // MARK: Images

        static func image(frozenLake snapshot: FrozenLakeRenderSnapshot) -> CGImage? {
            render(frozenLakeSize(rows: snapshot.rows, cols: snapshot.cols)) {
                draw(frozenLake: snapshot, on: $0)
            }
        }

        static func image(cliffWalking snapshot: CliffWalkingRenderSnapshot) -> CGImage? {
            render(cliffWalkingSize) { draw(cliffWalking: snapshot, on: $0) }
        }

        static func image(taxi snapshot: TaxiRenderSnapshot) -> CGImage? {
            render(taxiSize) { draw(taxi: snapshot, on: $0) }
        }

        static func image(blackjack snapshot: BlackjackRenderSnapshot) -> CGImage? {
            render(blackjackSize) { draw(blackjack: snapshot, on: $0) }
        }

        private static func render(_ size: CGSize, _ draw: (FrameCanvas) -> Void) -> CGImage? {
            FrameCanvas.image(
                width: Int(size.width),
                height: Int(size.height),
                origin: .topLeft,
                draw: draw
            )
        }

        // MARK: FrozenLake

        static func draw(frozenLake snapshot: FrozenLakeRenderSnapshot, on canvas: FrameCanvas) {
            let cell = CGSize(
                width: canvas.size.width / CGFloat(snapshot.cols),
                height: canvas.size.height / CGFloat(snapshot.rows)
            )
            func rect(_ row: Int, _ col: Int) -> CGRect {
                CGRect(
                    x: CGFloat(col) * cell.width,
                    y: CGFloat(row) * cell.height,
                    width: cell.width,
                    height: cell.height
                )
            }

            for row in 0..<snapshot.rows {
                for col in 0..<snapshot.cols {
                    let color: FrameColor
                    switch snapshot.tiles[row][col] {
                    case "S": color = FrameColor(red: 0.6, green: 0.8, blue: 1.0)
                    case "G": color = FrameColor.green.opacity(0.8)
                    case "H": color = FrameColor.blue.opacity(0.5)
                    default: color = FrameColor.cyan.opacity(0.7)
                    }
                    canvas.fill(rect(row, col), color)
                }
            }
            for row in 0..<snapshot.rows {
                for col in 0..<snapshot.cols {
                    canvas.stroke(rect(row, col), FrameColor.white.opacity(0.4))
                }
            }

            let row = snapshot.playerIndex / snapshot.cols
            let col = snapshot.playerIndex % snapshot.cols
            let inset = rect(row, col).insetBy(dx: cell.width * 0.2, dy: cell.height * 0.2)
            let isHole = snapshot.tile(at: snapshot.playerIndex) == "H"
            canvas.fill(roundedRect: inset, radius: 6, isHole ? .red : .orange)

            if let direction = snapshot.lastAction {
                let indicator = CGSize(width: cell.width * 0.2, height: cell.height * 0.2)
                var indicatorRect = CGRect(
                    x: inset.midX - indicator.width / 2,
                    y: inset.midY - indicator.height / 2,
                    width: indicator.width,
                    height: indicator.height
                )
                switch direction {
                case 0: indicatorRect.origin.x -= indicator.width
                case 1: indicatorRect.origin.y += indicator.height
                case 2: indicatorRect.origin.x += indicator.width
                case 3: indicatorRect.origin.y -= indicator.height
                default: break
                }
                canvas.fill(roundedRect: indicatorRect, radius: 4, FrameColor.white.opacity(0.9))
            }
        }

        // MARK: CliffWalking

        static func draw(cliffWalking snapshot: CliffWalkingRenderSnapshot, on canvas: FrameCanvas) {
            let cellWidth: CGFloat = 50
            let cellHeight: CGFloat = 50
            let rows = 4
            let cols = 12
            func origin(_ row: Int, _ col: Int) -> CGPoint {
                CGPoint(x: 20 + CGFloat(col) * cellWidth, y: 20 + CGFloat(row) * cellHeight)
            }
            func center(_ row: Int, _ col: Int) -> CGPoint {
                origin(row, col).offset(cellWidth / 2, cellHeight / 2)
            }
            func rect(_ row: Int, _ col: Int) -> CGRect {
                CGRect(origin: origin(row, col), size: CGSize(width: cellWidth, height: cellHeight))
            }

            canvas.fill(CGRect(origin: .zero, size: canvas.size), FrameColor(red: 0.4, green: 0.6, blue: 0.4))
            for row in 0..<rows {
                for col in 0..<cols {
                    let alternate = (row + col) % 2 == 0
                    canvas.fill(
                        rect(row, col),
                        alternate
                            ? FrameColor(red: 0.5, green: 0.7, blue: 0.5)
                            : FrameColor(red: 0.45, green: 0.65, blue: 0.45)
                    )
                    canvas.stroke(rect(row, col), FrameColor(white: 0.3, alpha: 0.3))
                }
            }

            for col in 1..<(cols - 1) {
                let cliff = rect(3, col)
                canvas.fill(cliff, FrameColor(red: 0.3, green: 0.15, blue: 0.1))
                canvas.clipped(to: cliff) {
                    for i in stride(from: CGFloat(0), to: cellWidth + cellHeight, by: 8) {
                        canvas.line(
                            from: CGPoint(x: cliff.minX + i, y: cliff.minY),
                            to: CGPoint(x: cliff.minX, y: cliff.minY + i),
                            FrameColor.red.opacity(0.4),
                            width: 2
                        )
                    }
                }
                canvas.text("!", centeredAt: center(3, col), size: 20, .yellow, bold: true)
            }

            let start = center(3, 0)
            canvas.line(
                from: start.offset(-10, 15),
                to: start.offset(-10, -15),
                .white,
                width: 3
            )
            let flag = [start.offset(-10, -15), start.offset(10, -7), start.offset(-10, 1)]
            canvas.fill(polygon: flag, .green)
            canvas.stroke(polygon: flag, .white)
            canvas.text("S", centeredAt: start.offset(0, 10), size: 12, .white, bold: true)

            let goal = center(3, 11)
            let star = (0..<10).map { index -> CGPoint in
                let radius: CGFloat = index % 2 == 0 ? 18 : 8
                let angle = CGFloat(index) * .pi / 5 - .pi / 2
                return goal.offset(cos(angle) * radius, sin(angle) * radius)
            }
            canvas.fill(polygon: star, .yellow)
            canvas.stroke(polygon: star, .orange, width: 2)
            canvas.text("G", centeredAt: goal, size: 10, .orange, bold: true)

            let player = center(snapshot.playerRow, snapshot.playerCol)
            let bodyRadius: CGFloat = 14
            canvas.fill(circle: player, radius: bodyRadius, .blue)
            canvas.stroke(circle: player, radius: bodyRadius, .white, width: 2)
            if let action = snapshot.lastAction {
                let angle: CGFloat
                switch action {
                case 0: angle = -.pi / 2
                case 2: angle = .pi / 2
                case 3: angle = .pi
                default: angle = 0
                }
                canvas.fill(polygon: arrow(at: player, angle: angle, distance: bodyRadius + 2), .white)
            }
        }

        private static func arrow(at center: CGPoint, angle: CGFloat, distance: CGFloat) -> [CGPoint] {
            let length: CGFloat = 8
            let width: CGFloat = 6
            let tip = center.offset(cos(angle) * distance, sin(angle) * distance)
            let back = tip.offset(-cos(angle) * length, -sin(angle) * length)
            let side = CGPoint(x: cos(angle + .pi / 2) * width / 2, y: sin(angle + .pi / 2) * width / 2)
            return [tip, back.offset(side.x, side.y), back.offset(-side.x, -side.y)]
        }

        // MARK: Taxi

        private static let taxiLocations: [(row: Int, col: Int)] = [(0, 0), (0, 4), (4, 0), (4, 3)]
        private static let taxiLocationColors: [FrameColor] = [.red, .green, .yellow, .blue]
        private static let taxiLocationLabels = ["R", "G", "Y", "B"]
        private static let taxiWalls: [((Int, Int), (Int, Int))] = [
            ((0, 1), (1, 1)),
            ((3, 0), (4, 0)),
            ((3, 2), (4, 2)),
        ]

        static func draw(taxi snapshot: TaxiRenderSnapshot, on canvas: FrameCanvas) {
            let cellSize: CGFloat = 60
            func origin(_ row: Int, _ col: Int) -> CGPoint {
                CGPoint(x: 20 + CGFloat(col) * cellSize, y: 20 + CGFloat(row) * cellSize)
            }
            func center(_ row: Int, _ col: Int) -> CGPoint {
                origin(row, col).offset(cellSize / 2, cellSize / 2)
            }

            canvas.fill(CGRect(origin: .zero, size: canvas.size), FrameColor(red: 0.2, green: 0.2, blue: 0.25))
            for row in 0..<5 {
                for col in 0..<5 {
                    let rect = CGRect(origin: origin(row, col), size: CGSize(width: cellSize, height: cellSize))
                    canvas.fill(rect, FrameColor(red: 0.3, green: 0.3, blue: 0.35))
                    canvas.stroke(rect, FrameColor.gray.opacity(0.3))
                }
            }

            for (index, location) in taxiLocations.enumerated() {
                let corner = origin(location.row, location.col)
                canvas.fill(
                    CGRect(origin: corner, size: CGSize(width: cellSize, height: cellSize)),
                    taxiLocationColors[index].opacity(0.4)
                )
                canvas.text(
                    taxiLocationLabels[index],
                    centeredAt: corner.offset(12, 12),
                    size: 14,
                    .white,
                    bold: true
                )
            }

            for (start, end) in taxiWalls {
                let startOrigin = origin(start.0, start.1)
                let endOrigin = origin(end.0, end.1)
                canvas.line(
                    from: startOrigin,
                    to: CGPoint(x: endOrigin.x, y: endOrigin.y + cellSize),
                    .white,
                    width: 4,
                    cap: .round
                )
            }

            if taxiLocations.indices.contains(snapshot.destIdx) {
                let destination = taxiLocations[snapshot.destIdx]
                let flagCenter = center(destination.row, destination.col)
                canvas.line(
                    from: flagCenter.offset(10, 15),
                    to: flagCenter.offset(10, -15),
                    .white,
                    width: 2
                )
                canvas.fill(
                    polygon: [
                        flagCenter.offset(10, -15),
                        flagCenter.offset(30, -7),
                        flagCenter.offset(10, 1),
                    ],
                    FrameColor(red: 1, green: 0, blue: 1)
                )
            }

            if snapshot.passIdx < 4 {
                let passenger = taxiLocations[snapshot.passIdx]
                drawPerson(at: center(passenger.row, passenger.col).offset(-12, 0), scale: 1, on: canvas)
            }

            let taxi = center(snapshot.taxiRow, snapshot.taxiCol)
            let hasPassenger = snapshot.passIdx == 4
            let bodyColor: FrameColor = hasPassenger ? .green : .yellow
            let bodyWidth: CGFloat = 36
            let bodyHeight: CGFloat = 20
            let roofWidth: CGFloat = 20
            let roofHeight: CGFloat = 12
            let body = CGRect(
                x: taxi.x - bodyWidth / 2,
                y: taxi.y - bodyHeight / 2 + 4,
                width: bodyWidth,
                height: bodyHeight
            )
            canvas.fill(roundedRect: body, radius: 4, bodyColor)
            canvas.stroke(roundedRect: body, radius: 4, .black)
            let roof = CGRect(
                x: taxi.x - roofWidth / 2,
                y: taxi.y - bodyHeight / 2 - roofHeight + 6,
                width: roofWidth,
                height: roofHeight
            )
            canvas.fill(roundedRect: roof, radius: 3, bodyColor.opacity(0.9))
            canvas.stroke(roundedRect: roof, radius: 3, .black)
            canvas.fill(
                roundedRect: CGRect(
                    x: roof.minX + 3,
                    y: roof.minY + 3,
                    width: roofWidth - 6,
                    height: roofHeight - 6
                ),
                radius: 2,
                FrameColor(white: 0.8)
            )
            for dx in [-bodyWidth / 3, bodyWidth / 3] {
                let wheel = taxi.offset(dx, bodyHeight / 2 + 2)
                canvas.fill(circle: wheel, radius: 5, .black)
                canvas.fill(circle: wheel, radius: 2, .gray)
            }
            if hasPassenger {
                drawPerson(at: taxi.offset(18, -12), scale: 0.5, on: canvas)
            }
        }

        private static func drawPerson(at point: CGPoint, scale: CGFloat, on canvas: FrameCanvas) {
            let color = FrameColor.cyan
            let width = 2 * scale
            canvas.fill(circle: point.offset(0, -10 * scale), radius: 6 * scale, color)
            canvas.line(
                from: point.offset(0, -4 * scale),
                to: point.offset(0, 10 * scale),
                color,
                width: width,
                cap: .round
            )
            canvas.line(
                from: point.offset(-8 * scale, 2 * scale),
                to: point.offset(8 * scale, 2 * scale),
                color,
                width: width,
                cap: .round
            )
            for dx in [-6 * scale, 6 * scale] {
                canvas.line(
                    from: point.offset(0, 10 * scale),
                    to: point.offset(dx, 20 * scale),
                    color,
                    width: width,
                    cap: .round
                )
            }
        }

        // MARK: Blackjack

        static func draw(blackjack snapshot: BlackjackRenderSnapshot, on canvas: FrameCanvas) {
            let cardWidth: CGFloat = 70
            let cardHeight: CGFloat = 100
            let spacing: CGFloat = 20
            let width = canvas.size.width

            canvas.fill(CGRect(origin: .zero, size: canvas.size), FrameColor(7, 99, 36))

            canvas.text(
                "Dealer: \(snapshot.dealerCard)",
                centeredAt: CGPoint(x: spacing + 60, y: spacing + 12),
                size: 24,
                .white,
                bold: true
            )
            let dealerY = spacing + 50
            drawCard(
                at: CGPoint(x: width / 2 - cardWidth - spacing / 2, y: dealerY),
                value: snapshot.dealerCardValueStr,
                suit: snapshot.dealerCardSuit,
                faceUp: true,
                on: canvas
            )
            drawCard(
                at: CGPoint(x: width / 2 + spacing / 2, y: dealerY),
                value: "?",
                suit: "",
                faceUp: false,
                on: canvas
            )

            let playerY = cardHeight + 100
            canvas.text(
                "Player: \(snapshot.playerSum)",
                centeredAt: CGPoint(x: spacing + 70, y: playerY),
                size: 24,
                .white,
                bold: true
            )
            if snapshot.usableAce {
                canvas.text(
                    "(usable ace)",
                    centeredAt: CGPoint(x: spacing + 180, y: playerY),
                    size: 16,
                    FrameColor.white.opacity(0.8)
                )
            }
            let count = snapshot.playerCardValueStrs.count
            let totalWidth = CGFloat(count) * cardWidth + CGFloat(max(0, count - 1)) * spacing
            let startX = (width - totalWidth) / 2
            for index in 0..<count {
                drawCard(
                    at: CGPoint(x: startX + CGFloat(index) * (cardWidth + spacing), y: playerY + 30),
                    value: snapshot.playerCardValueStrs[index],
                    suit: index < snapshot.playerCardSuits.count ? snapshot.playerCardSuits[index] : "",
                    faceUp: true,
                    on: canvas
                )
            }
        }

        private static func drawCard(
            at origin: CGPoint,
            value: String,
            suit: String,
            faceUp: Bool,
            on canvas: FrameCanvas
        ) {
            let cardWidth: CGFloat = 70
            let cardHeight: CGFloat = 100
            let radius: CGFloat = 8
            let rect = CGRect(origin: origin, size: CGSize(width: cardWidth, height: cardHeight))

            guard faceUp else {
                canvas.fill(roundedRect: rect, radius: radius, FrameColor(red: 0.1, green: 0.2, blue: 0.6))
                canvas.stroke(roundedRect: rect, radius: radius, .white, width: 2)
                canvas.stroke(
                    roundedRect: rect.insetBy(dx: 5, dy: 5),
                    radius: radius - 2,
                    FrameColor.white.opacity(0.5)
                )
                return
            }

            canvas.fill(roundedRect: rect, radius: radius, .white)
            canvas.stroke(roundedRect: rect, radius: radius, .black)
            let color: FrameColor = (suit == "H" || suit == "D") ? .red : .black
            let symbol: String
            switch suit {
            case "H": symbol = "♥"
            case "D": symbol = "♦"
            case "C": symbol = "♣"
            case "S": symbol = "♠"
            default: symbol = ""
            }
            canvas.text(value, centeredAt: origin.offset(15, 15), size: 20, color, bold: true)
            canvas.text(symbol, centeredAt: origin.offset(15, 35), size: 14, color)
            canvas.text(symbol, centeredAt: origin.offset(cardWidth / 2, cardHeight / 2), size: 32, color)
        }
    }
#endif
