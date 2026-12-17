! =============================================================================
! Dedicated Velocity-Independent 2nd-Order Runge-Kutta-Nystrom Integrator
! for conservative gravitational potentials d^2 q / dt^2 = a(q) (Omega == 0).
!
! Method: DPRKN8 — Dormand, El-Mikkawy & Prince (1987) 8(6) FSAL
!   - 8 new force evaluations per step (FSAL: k9 = a(q1) reused as next k1)
!   - All 43 position and 79 velocity nonlinear SN-tree order conditions up to
!     order 8 (and all 6th-order embedded error conditions) verified to exact 0
!     in rational arithmetic.
!   - High-order continuous RKN dense output (Dense76):
!       * Evaluated ONLY on accepted steps containing >= 1 output sample.
!       * Uses 1 extra bootstrapped stage k10 = a(q(t0 + h/3)) (9 evals/step on
!         sampled steps, 8 on unsampled steps, vs 15 in DOP853 with IOUT=2).
!       * Exact nonlinear order O(h^8) in position q and O(h^7) in velocity v
!         with exact endpoint continuity q(0)=q0, v(0)=v0, q(1)=q1, v(1)=v1,
!         a(0)=k1, and exact consistency v(tau) = (1/h) dq/dtau.
!       * Because DPRKN8 is 8(6) (h ~ tol^(1/7)), O(h^8) q and O(h^7) v dense
!         errors scale as tol^(8/7) and tol, never degrading the 8th-order
!         solution across tolerances 1e-3..1e-12.
!   - Hairer/Gustafsson PI step-size controller (beta=0.04, expo=1/7-0.75*beta)
!     with NaN-safe rejection clamping and unclamped h_last return on exit.
! =============================================================================

module dprkn_mod
    use numeric_kinds, only: dp, i4b
    implicit none
    private
    public :: dprkn8_integrate

contains

    subroutine dprkn8_integrate(y, xend, rtol, atol, h_init, nmax, &
                                step_out, xout_init, n_pts, pos_t, vel_t, &
                                count_out, nfcn, nstep, naccpt, nrejct, h_last, idid)
        use interpolpot, only: ip_accel
        real(kind=dp), intent(inout) :: y(6)
        real(kind=dp), intent(in)    :: xend, rtol, atol, h_init, step_out, xout_init
        integer(kind=i4b), intent(in)  :: nmax, n_pts
        real(kind=dp), intent(out)   :: pos_t(n_pts, 3), vel_t(n_pts, 3)
        integer(kind=i4b), intent(out) :: count_out, nfcn, nstep, naccpt, nrejct, idid
        real(kind=dp), intent(out)   :: h_last

        ! Exact rational Butcher tableau (Dormand, El-Mikkawy & Prince 1987)
        real(kind=dp), parameter :: c2 = 1.0_dp/20.0_dp, c3 = 1.0_dp/10.0_dp, &
                                    c4 = 3.0_dp/10.0_dp, c5 = 0.5_dp, &
                                    c6 = 7.0_dp/10.0_dp, c7 = 9.0_dp/10.0_dp
        real(kind=dp), parameter :: a21 = 1.0_dp/800.0_dp
        real(kind=dp), parameter :: a31 = 1.0_dp/600.0_dp, a32 = 1.0_dp/300.0_dp
        real(kind=dp), parameter :: a41 = 9.0_dp/200.0_dp, a42 = -9.0_dp/100.0_dp, a43 = 9.0_dp/100.0_dp
        real(kind=dp), parameter :: a51 = -66701.0_dp/197352.0_dp, a52 = 28325.0_dp/32892.0_dp, &
                                    a53 = -2665.0_dp/5482.0_dp, a54 = 2170.0_dp/24669.0_dp
        real(kind=dp), parameter :: a61 = 227015747.0_dp/304251000.0_dp, a62 = -54897451.0_dp/30425100.0_dp, &
                                    a63 = 12942349.0_dp/10141700.0_dp, a64 = -9499.0_dp/304251.0_dp, &
                                    a65 = 539.0_dp/9250.0_dp
        real(kind=dp), parameter :: a71 = -1131891597.0_dp/901789000.0_dp, a72 = 41964921.0_dp/12882700.0_dp, &
                                    a73 = -6663147.0_dp/3220675.0_dp, a74 = 270954.0_dp/644135.0_dp, &
                                    a75 = -108.0_dp/5875.0_dp, a76 = 114.0_dp/1645.0_dp
        real(kind=dp), parameter :: a81 = 13836959.0_dp/3667458.0_dp, a82 = -17731450.0_dp/1833729.0_dp, &
                                    a83 = 1063919505.0_dp/156478208.0_dp, a84 = -33213845.0_dp/39119552.0_dp, &
                                    a85 = 13335.0_dp/28544.0_dp, a86 = -705.0_dp/14272.0_dp, &
                                    a87 = 1645.0_dp/57088.0_dp
        real(kind=dp), parameter :: b1 = 223.0_dp/7938.0_dp, b3 = 1175.0_dp/8064.0_dp, &
                                    b4 = 925.0_dp/6048.0_dp, b5 = 41.0_dp/448.0_dp, &
                                    b6 = 925.0_dp/14112.0_dp, b7 = 1175.0_dp/72576.0_dp
        real(kind=dp), parameter :: bp1 = 223.0_dp/7938.0_dp, bp3 = 5875.0_dp/36288.0_dp, &
                                    bp4 = 4625.0_dp/21168.0_dp, bp5 = 41.0_dp/224.0_dp, &
                                    bp6 = 4625.0_dp/21168.0_dp, bp7 = 5875.0_dp/36288.0_dp, &
                                    bp8 = 223.0_dp/7938.0_dp
        real(kind=dp), parameter :: bt1 = 223.0_dp/7938.0_dp - 7987313.0_dp/109941300.0_dp, &
                                    bt3 = 1175.0_dp/8064.0_dp - 1610737.0_dp/44674560.0_dp, &
                                    bt4 = 925.0_dp/6048.0_dp - 10023263.0_dp/33505920.0_dp, &
                                    bt5 = 41.0_dp/448.0_dp + 497221.0_dp/12409600.0_dp, &
                                    bt6 = 925.0_dp/14112.0_dp - 10023263.0_dp/78180480.0_dp, &
                                    bt7 = 1175.0_dp/72576.0_dp - 1610737.0_dp/402071040.0_dp
        real(kind=dp), parameter :: bpt1 = 223.0_dp/7938.0_dp - 7987313.0_dp/109941300.0_dp, &
                                    bpt3 = 5875.0_dp/36288.0_dp - 1610737.0_dp/40207104.0_dp, &
                                    bpt4 = 4625.0_dp/21168.0_dp - 10023263.0_dp/23454144.0_dp, &
                                    bpt5 = 41.0_dp/224.0_dp + 497221.0_dp/6204800.0_dp, &
                                    bpt6 = 4625.0_dp/21168.0_dp - 10023263.0_dp/23454144.0_dp, &
                                    bpt7 = 5875.0_dp/36288.0_dp - 1610737.0_dp/40207104.0_dp, &
                                    bpt8 = 223.0_dp/7938.0_dp + 4251941.0_dp/54970650.0_dp, &
                                    bpt9 = -3.0_dp/20.0_dp

        ! Dense76 continuous extension coefficients (c10 = 1/3, O(h^8) q, O(h^7) v)
        real(kind=dp), parameter :: c10_d = 1.0_dp/3.0_dp
        real(kind=dp), parameter :: dw2_1 = -8.37214723675270278e+00_dp
        real(kind=dp), parameter :: dw2_3 = 1.04909697301253040e+01_dp
        real(kind=dp), parameter :: dw2_4 = 6.91627411343598819e+00_dp
        real(kind=dp), parameter :: dw2_5 = 3.71049461707065475e+00_dp
        real(kind=dp), parameter :: dw2_6 = -4.24995727833853143e-01_dp
        real(kind=dp), parameter :: dw2_7 = -3.88659899504326389e-01_dp
        real(kind=dp), parameter :: dw2_8 = 2.18064403458936712e-01_dp
        real(kind=dp), parameter :: dw2_10 = -1.21500000000000004e+01_dp
        real(kind=dp), parameter :: dw3_1 = 2.90897027777550399e+01_dp
        real(kind=dp), parameter :: dw3_3 = -5.06937764032943008e+01_dp
        real(kind=dp), parameter :: dw3_4 = -3.26400341022891283e+01_dp
        real(kind=dp), parameter :: dw3_5 = -3.24152236977823591e+01_dp
        real(kind=dp), parameter :: dw3_6 = 4.06631510406007557e+00_dp
        real(kind=dp), parameter :: dw3_7 = 3.70437174485384491e+00_dp
        real(kind=dp), parameter :: dw3_8 = -2.11135542330316284e+00_dp
        real(kind=dp), parameter :: dw3_10 = 8.10000000000000000e+01_dp
        real(kind=dp), parameter :: dw4_1 = -4.90005922706025885e+01_dp
        real(kind=dp), parameter :: dw4_3 = 9.76651032862252464e+01_dp
        real(kind=dp), parameter :: dw4_4 = 5.92606165886932388e+01_dp
        real(kind=dp), parameter :: dw4_5 = 9.29566230982465243e+01_dp
        real(kind=dp), parameter :: dw4_6 = -1.41520818240051742e+01_dp
        real(kind=dp), parameter :: dw4_7 = -1.11311930100710565e+01_dp
        real(kind=dp), parameter :: dw4_8 = 6.65152413151381694e+00_dp
        real(kind=dp), parameter :: dw4_10 = -1.82250000000000000e+02_dp
        real(kind=dp), parameter :: dw5_1 = 3.96862747120508885e+01_dp
        real(kind=dp), parameter :: dw5_3 = -8.50536157490974745e+01_dp
        real(kind=dp), parameter :: dw5_4 = -4.55628491920233785e+01_dp
        real(kind=dp), parameter :: dw5_5 = -1.04165810018050536e+02_dp
        real(kind=dp), parameter :: dw5_6 = 2.05085793794051909e+01_dp
        real(kind=dp), parameter :: dw5_7 = 1.28630509175691934e+01_dp
        real(kind=dp), parameter :: dw5_8 = -8.37563004985387671e+00_dp
        real(kind=dp), parameter :: dw5_10 = 1.70099999999999994e+02_dp
        real(kind=dp), parameter :: dw6_1 = -1.23751452638817252e+01_dp
        real(kind=dp), parameter :: dw6_3 = 2.77532183864821498e+01_dp
        real(kind=dp), parameter :: dw6_4 = 1.22444827660306004e+01_dp
        real(kind=dp), parameter :: dw6_5 = 4.00969517148014418e+01_dp
        real(kind=dp), parameter :: dw6_6 = -9.77932675777892335e+00_dp
        real(kind=dp), parameter :: dw6_7 = -4.88567050240673861e+00_dp
        real(kind=dp), parameter :: dw6_8 = 3.64548965675319447e+00_dp
        real(kind=dp), parameter :: dw6_10 = -5.67000000000000028e+01_dp

        ! Hairer/Gustafsson PI step-size controller parameters
        real(kind=dp), parameter :: beta_pi = 0.04_dp
        real(kind=dp), parameter :: expo_pi = 1.0_dp/7.0_dp - 0.75_dp * beta_pi
        real(kind=dp), parameter :: expo_i  = 1.0_dp/7.0_dp
        real(kind=dp), parameter :: uround  = 2.220446049250313e-16_dp

        real(kind=dp) :: q(3), v(3), q1(3), v1(3), qt(3)
        real(kind=dp) :: k1(3), k2(3), k3(3), k4(3), k5(3), k6(3), k7(3), k8(3), k9(3), k10(3)
        real(kind=dp) :: eq(3), ev(3), scq(3), scv(3), hv0(3)
        real(kind=dp) :: pv1(3), pv2(3), pv3(3), pv4(3), pv5(3), pv6(3)
        real(kind=dp) :: pq1(3), pq2(3), pq3(3), pq4(3), pq5(3), pq6(3)
        real(kind=dp) :: x, xph, h, h_save, h2, inv_h, xout, err, fac, facold, tau
        logical :: last, reject
        integer(kind=i4b) :: i

        q = y(1:3); v = y(4:6)
        x = 0.0_dp
        xout = xout_init
        count_out = 0
        nfcn = 0; nstep = 0; naccpt = 0; nrejct = 0
        idid = 1
        facold = 1.0e-4_dp
        h = h_init
        if (h <= 0.0_dp) h = min(step_out, xend * 1.0e-3_dp)
        h = min(h, xend)
        h_save = h
        last = .false.; reject = .false.

        call ip_accel(q(1), q(2), q(3), k1(1), k1(2), k1(3))
        nfcn = nfcn + 1

        do
            if (nstep >= nmax) then
                idid = -2; exit
            end if
            if (0.1_dp * abs(h) <= abs(x) * uround) then
                idid = -3; exit
            end if
            h_save = h
            if (x + 1.01_dp * h >= xend) then
                h = xend - x
                last = .true.
            end if

            h2 = h * h
            qt = q + (c2*h)*v + (h2*a21)*k1
            call ip_accel(qt(1), qt(2), qt(3), k2(1), k2(2), k2(3))
            qt = q + (c3*h)*v + h2*(a31*k1 + a32*k2)
            call ip_accel(qt(1), qt(2), qt(3), k3(1), k3(2), k3(3))
            qt = q + (c4*h)*v + h2*(a41*k1 + a42*k2 + a43*k3)
            call ip_accel(qt(1), qt(2), qt(3), k4(1), k4(2), k4(3))
            qt = q + (c5*h)*v + h2*(a51*k1 + a52*k2 + a53*k3 + a54*k4)
            call ip_accel(qt(1), qt(2), qt(3), k5(1), k5(2), k5(3))
            qt = q + (c6*h)*v + h2*(a61*k1 + a62*k2 + a63*k3 + a64*k4 + a65*k5)
            call ip_accel(qt(1), qt(2), qt(3), k6(1), k6(2), k6(3))
            qt = q + (c7*h)*v + h2*(a71*k1 + a72*k2 + a73*k3 + a74*k4 + a75*k5 + a76*k6)
            call ip_accel(qt(1), qt(2), qt(3), k7(1), k7(2), k7(3))
            qt = q + h*v + h2*(a81*k1 + a82*k2 + a83*k3 + a84*k4 + a85*k5 + a86*k6 + a87*k7)
            call ip_accel(qt(1), qt(2), qt(3), k8(1), k8(2), k8(3))
            q1 = q + h*v + h2*(b1*k1 + b3*k3 + b4*k4 + b5*k5 + b6*k6 + b7*k7)
            call ip_accel(q1(1), q1(2), q1(3), k9(1), k9(2), k9(3))
            nfcn = nfcn + 8
            nstep = nstep + 1

            v1 = v + h*(bp1*k1 + bp3*k3 + bp4*k4 + bp5*k5 + bp6*k6 + bp7*k7 + bp8*k8)

            eq = h2*(bt1*k1 + bt3*k3 + bt4*k4 + bt5*k5 + bt6*k6 + bt7*k7)
            ev = h *(bpt1*k1 + bpt3*k3 + bpt4*k4 + bpt5*k5 + bpt6*k6 + bpt7*k7 + bpt8*k8 + bpt9*k9)
            err = 0.0_dp
            do i = 1, 3
                scq(i) = atol + rtol * max(abs(q(i)), abs(q1(i)))
                scv(i) = atol + rtol * max(abs(v(i)), abs(v1(i)))
                err = err + (eq(i)/scq(i))**2 + (ev(i)/scv(i))**2
            end do
            err = sqrt(err / 6.0_dp)

            if (err <= 1.0_dp) then
                naccpt = naccpt + 1
                xph = x + h
                if (xph >= xout .and. count_out < n_pts) then
                    ! Bootstrapped stage k10 at c10 = 1/3 (evaluated only on sampled steps)
                    qt = q + (c10_d*h)*v + h2*((9.51541366281666648e-03_dp)*k1 + &
                        (3.72257794026949751e-02_dp)*k3 + &
                        (1.00588385336917423e-02_dp)*k4 + &
                        (-1.56071198738094025e-03_dp)*k5 + &
                        (3.56804491400335524e-04_dp)*k6 + &
                        (-3.77140317327704082e-05_dp)*k7 + &
                        (-2.85451593445196825e-06_dp)*k8)
                    call ip_accel(qt(1), qt(2), qt(3), k10(1), k10(2), k10(3))
                    nfcn = nfcn + 1

                    inv_h = 1.0_dp / h
                    hv0 = h * v
                    pv1 = h * k1
                    pq1 = 0.5_dp * h2 * k1
                    pv2 = h * (dw2_1*k1 + &
                        dw2_3*k3 + &
                        dw2_4*k4 + &
                        dw2_5*k5 + &
                        dw2_6*k6 + &
                        dw2_7*k7 + &
                        dw2_8*k8 + &
                        dw2_10*k10)
                    pq2 = (h / 3.0_dp) * pv2
                    pv3 = h * (dw3_1*k1 + &
                        dw3_3*k3 + &
                        dw3_4*k4 + &
                        dw3_5*k5 + &
                        dw3_6*k6 + &
                        dw3_7*k7 + &
                        dw3_8*k8 + &
                        dw3_10*k10)
                    pq3 = (h / 4.0_dp) * pv3
                    pv4 = h * (dw4_1*k1 + &
                        dw4_3*k3 + &
                        dw4_4*k4 + &
                        dw4_5*k5 + &
                        dw4_6*k6 + &
                        dw4_7*k7 + &
                        dw4_8*k8 + &
                        dw4_10*k10)
                    pq4 = (h / 5.0_dp) * pv4
                    pv5 = h * (dw5_1*k1 + &
                        dw5_3*k3 + &
                        dw5_4*k4 + &
                        dw5_5*k5 + &
                        dw5_6*k6 + &
                        dw5_7*k7 + &
                        dw5_8*k8 + &
                        dw5_10*k10)
                    pq5 = (h / 6.0_dp) * pv5
                    pv6 = h * (dw6_1*k1 + &
                        dw6_3*k3 + &
                        dw6_4*k4 + &
                        dw6_5*k5 + &
                        dw6_6*k6 + &
                        dw6_7*k7 + &
                        dw6_8*k8 + &
                        dw6_10*k10)
                    pq6 = (h / 7.0_dp) * pv6

                    do while (xph >= xout .and. count_out < n_pts)
                        count_out = count_out + 1
                        tau = (xout - x) * inv_h
                        pos_t(count_out, 1) = q(1) + tau*(hv0(1) + tau*(pq1(1) + tau*(pq2(1) + tau*(pq3(1) + &
                            tau*(pq4(1) + tau*(pq5(1) + tau*pq6(1)))))))
                        pos_t(count_out, 2) = q(2) + tau*(hv0(2) + tau*(pq1(2) + tau*(pq2(2) + tau*(pq3(2) + &
                            tau*(pq4(2) + tau*(pq5(2) + tau*pq6(2)))))))
                        pos_t(count_out, 3) = q(3) + tau*(hv0(3) + tau*(pq1(3) + tau*(pq2(3) + tau*(pq3(3) + &
                            tau*(pq4(3) + tau*(pq5(3) + tau*pq6(3)))))))
                        vel_t(count_out, 1) = v(1) + tau*(pv1(1) + tau*(pv2(1) + tau*(pv3(1) + &
                            tau*(pv4(1) + tau*(pv5(1) + tau*pv6(1))))))
                        vel_t(count_out, 2) = v(2) + tau*(pv1(2) + tau*(pv2(2) + tau*(pv3(2) + &
                            tau*(pv4(2) + tau*(pv5(2) + tau*pv6(2))))))
                        vel_t(count_out, 3) = v(3) + tau*(pv1(3) + tau*(pv2(3) + tau*(pv3(3) + &
                            tau*(pv4(3) + tau*(pv5(3) + tau*pv6(3))))))
                        xout = xout + step_out
                    end do
                end if

                x = xph
                q = q1; v = v1; k1 = k9
                if (last) then
                    ! Return unclamped step size to next dither (never a tiny final sliver)
                    h_last = h_save
                    exit
                end if
                fac = 0.9_dp * (max(err, 1.0e-15_dp)**(-expo_pi)) * (facold**beta_pi)
                fac = min(5.0_dp, max(0.2_dp, fac))
                facold = max(err, 1.0e-4_dp)
                if (reject) fac = min(1.0_dp, fac)
                h = h * fac
                reject = .false.
            else
                if (naccpt >= 1) nrejct = nrejct + 1
                fac = 0.9_dp * (err**(-expo_i))
                if (fac >= 0.1_dp .and. fac <= 0.5_dp) then
                    h = h * fac
                else if (fac > 0.5_dp) then
                    h = h * 0.5_dp
                else
                    h = h * 0.1_dp
                end if
                reject = .true.
                last = .false.
            end if
        end do
        y(1:3) = q; y(4:6) = v
        if (.not. last) h_last = h
    end subroutine dprkn8_integrate

end module dprkn_mod
