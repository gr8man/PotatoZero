//! Regresje oceny sieci: bezpieczeństwo przy skrajnych stałych kwantyzacji.

#[test]
fn output_saturates_instead_of_overflowing_at_extreme_quantization() {
    let net = nnue::Network {
        hidden: 1,
        pairwise: false,
        scale: i32::MAX,
        qa: i32::MAX,
        qb: 1,
        w0: vec![0; nnue::INPUTS],
        b0: vec![0],
        w1: vec![32767, 32767],
        b1: i32::MAX,
    };
    assert_eq!(net.output(&[30000], &[30000]), i32::MAX);
}

#[test]
fn output_handles_zero_quantization_constants_without_panicking() {
    let net = nnue::Network {
        hidden: 1,
        pairwise: false,
        scale: i32::MAX,
        qa: 0,
        qb: 0,
        w0: vec![0; nnue::INPUTS],
        b0: vec![0],
        w1: vec![32767, 32767],
        b1: i32::MAX,
    };
    // qa == 0 omija dzielenie przez zero, zerowy mianownik skali daje 0.
    assert_eq!(net.output(&[30000], &[30000]), 0);
}

#[test]
fn small_for_cache_recomputes_when_network_mutates_or_reuses_address() {
    let pos = chess::Position::startpos();
    let mut net = nnue::random_network(32, 7);
    assert!(net.small_output_weights());

    let mut acc = nnue::AccStack::new(net.hidden, 4);
    acc.refresh(0, &pos, &net);
    let initial = acc.evaluate(0, pos.side_to_move(), &net);
    assert_eq!(
        initial,
        net.output(
            acc.get(0, pos.side_to_move()),
            acc.get(0, !pos.side_to_move())
        )
    );

    // Mutacja w tym samym miejscu w pamięci (symulacja ponownego użycia adresu po EvalFile).
    net.w1[0] = 500;
    assert!(!net.small_output_weights());
    acc.refresh(0, &pos, &net);
    let updated = acc.evaluate(0, pos.side_to_move(), &net);
    assert_eq!(
        updated,
        net.output(
            acc.get(0, pos.side_to_move()),
            acc.get(0, !pos.side_to_move())
        )
    );
}
