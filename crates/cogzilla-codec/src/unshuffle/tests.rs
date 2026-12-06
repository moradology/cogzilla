use super::*;

#[test]
fn unshuffle_planes_2_4_8_exact() {
    for count in [0usize, 1, 15, 16, 17, 33, 64] {
        let p0: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(3) + 1) as u8).collect();
        let p1: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(5) + 2) as u8).collect();
        let p2: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(7) + 3) as u8).collect();
        let p3: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(11) + 4) as u8).collect();
        let p4: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(13) + 5) as u8).collect();
        let p5: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(17) + 6) as u8).collect();
        let p6: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(19) + 7) as u8).collect();
        let p7: Vec<u8> = (0..count).map(|i| (i.wrapping_mul(23) + 8) as u8).collect();

        let mut out2 = vec![0u8; count * 2];
        unshuffle_planes_2(&p0, &p1, &mut out2);
        for i in 0..count {
            assert_eq!(&out2[i * 2..i * 2 + 2], &[p0[i], p1[i]]);
        }

        let mut out4 = vec![0u8; count * 4];
        unshuffle_planes_4(&p0, &p1, &p2, &p3, &mut out4);
        for i in 0..count {
            assert_eq!(&out4[i * 4..i * 4 + 4], &[p0[i], p1[i], p2[i], p3[i]]);
        }

        let mut out8 = vec![0u8; count * 8];
        unshuffle_planes_8([&p0, &p1, &p2, &p3, &p4, &p5, &p6, &p7], &mut out8);
        for i in 0..count {
            assert_eq!(
                &out8[i * 8..i * 8 + 8],
                &[p0[i], p1[i], p2[i], p3[i], p4[i], p5[i], p6[i], p7[i]]
            );
        }
    }
}
