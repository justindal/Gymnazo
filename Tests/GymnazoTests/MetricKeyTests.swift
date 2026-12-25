import Testing

@testable import Gymnazo

@Suite("Metric keys")
struct MetricKeyTests {
    @Test(arguments: [
        ("loss", MetricKey.loss), ("actorLoss", .actorLoss), ("criticLoss", .criticLoss),
        ("tdError", .tdError), ("meanQValue", .meanQValue), ("learningRate", .learningRate),
        ("entCoef", .entCoef),
    ])
    func findsShortAndLoggedNames(name: String, metric: MetricKey) {
        #expect([name: 0.5][metric] == 0.5)
        #expect([metric.rawValue: 0.5][metric] == 0.5)
        #expect(["other": 0.5][metric] == nil)
    }

    @Test
    func stringsStillLookUpExactNames() {
        let metrics = ["loss": 0.5]
        #expect(metrics["loss"] == 0.5)
        #expect(metrics[LogKey.Train.loss] == nil)
    }

    @Test
    func loggerSharesValuesBetweenKeysAndStrings() {
        let logger = StandardLogger(outputs: [])
        logger.record(.loss, value: 0.5)
        logger.record(LogKey.Time.fps, value: 60)
        #expect(logger.getLatest(LogKey.Train.loss) == 0.5)
        #expect(logger.getLatest(.fps) == 60)
        logger.dump(step: 10)
        #expect(logger.getHistory(.loss).map(\.step) == [10])
        #expect(logger.getHistory(.loss).map(\.value) == [0.5])
    }

    @Test
    func acceptsYourOwnNames() {
        let coins = MetricKey("rollout/coins_collected")
        let logger = StandardLogger(outputs: [])
        logger.record(coins, value: 3)
        #expect(logger.getLatest("rollout/coins_collected") == 3)
    }
}
