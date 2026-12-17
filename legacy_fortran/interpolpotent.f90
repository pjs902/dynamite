module interpolpot
    use numeric_kinds
    implicit none
    private

    public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop, ip_export_c

    ! C2 uniform tricubic B-spline over (ln r, eta, xi) for the smooth triaxial
    ! MGE stellar potential (tp_accel). Black hole, dark matter halo, and sBH
    ! forces are added analytically to machine precision via bh_and_dm_accel.
    integer(kind=i4b), private, parameter :: nRadius = 320, nTheta = 56, nPhi = 32
    integer(kind=i4b), private, parameter :: GRID_MAGIC = 315
    real(kind=dp), private, allocatable, target :: cx(:, :, :), cy(:, :, :), cz(:, :, :)
    real(kind=dp), private :: etastep, xistep, rlogstep, rlogminp, rmin2, rmax2
    real(kind=dp), private :: inv_etastep, inv_xistep, inv_lnrstep, lnrminp, rc3
    real(kind=dp), private :: core_ax, core_ay, core_az
    logical, private :: use_harmonic_core = .false.
    integer(kind=8), private :: count_Rmin = 0, count_Rmax = 0

contains

    subroutine ip_setup()
        use dmpotent, only: dm_setup
        use triaxpotent, only: tp_setup
        integer(kind=i4b) :: error
        error = 1
        call alloc_coeffs()
        call tp_setup()
        call dm_setup()
        call ip_read(error)
        if (error == 0) then
            call ip_init_recip()
            call ip_testaccuracy(error)
        end if
        if (error /= 0) then
            call ip_setup_grid()
            call ip_init_recip()
            call ip_save()
            call ip_testaccuracy(error)
            if (error /= 0) error stop "failed to setup interpolation grid"
        end if
        print *, "  * Potential interpolation setup (C2 tricubic B-spline + analytic BH/DM)"
    end subroutine ip_setup

    subroutine ip_setup_bar()
        use dmpotent, only: dm_setup
        use triaxpotent, only: tp_setup_bar
        integer(kind=i4b) :: error
        error = 1
        call alloc_coeffs()
        call tp_setup_bar()
        call dm_setup()
        call ip_read(error)
        if (error == 0) then
            call ip_init_recip()
            call ip_testaccuracy(error)
        end if
        if (error /= 0) then
            call ip_setup_grid()
            call ip_init_recip()
            call ip_save()
            call ip_testaccuracy(error)
            if (error /= 0) error stop "failed to setup interpolation grid"
        end if
        print *, "  * Potential interpolation setup (C2 tricubic B-spline + analytic BH/DM, bar)"
    end subroutine ip_setup_bar

    subroutine alloc_coeffs()
        if (allocated(cx)) deallocate(cx, cy, cz)
        allocate(cx(0:nRadius+1, 0:nTheta+1, 0:nPhi+1))
        allocate(cy(0:nRadius+1, 0:nTheta+1, 0:nPhi+1))
        allocate(cz(0:nRadius+1, 0:nTheta+1, 0:nPhi+1))
    end subroutine alloc_coeffs

    subroutine ip_stop()
        use dmpotent, only: dm_stop
        print *, "  * Number of times inside rmin:", count_Rmin
        print *, "  * Number of times outside rmax:", count_Rmax
        if (allocated(cx)) deallocate(cx, cy, cz)
        call dm_stop()
    end subroutine ip_stop

    subroutine solve_tridiag_bspline(n, f, c, bc_mode)
        ! Solve (1/6) c_{i-1} + (4/6) c_i + (1/6) c_{i+1} = f_i for i=1..n
        ! and populate ghost cells c(0) and c(n+1).
        ! bc_mode = 0: natural (zero second derivative at both ends)
        ! bc_mode = 1: symmetric (zero first derivative at both ends: c_0=c_2, c_{n+1}=c_{n-1})
        integer(kind=i4b), intent(in) :: n, bc_mode
        real(kind=dp), intent(in)  :: f(n)
        real(kind=dp), intent(out) :: c(0:n+1)
        real(kind=dp) :: dl(n), d(n), du(n), rhs(n), factor
        integer(kind=i4b) :: i

        dl(:)  = 1.0_dp / 6.0_dp
        d(:)   = 4.0_dp / 6.0_dp
        du(:)  = 1.0_dp / 6.0_dp
        rhs(:) = f(:)

        if (bc_mode == 0) then
            d(1) = 1.0_dp; du(1) = 0.0_dp; dl(1) = 0.0_dp
            d(n) = 1.0_dp; dl(n) = 0.0_dp; du(n) = 0.0_dp
        else
            dl(1) = 0.0_dp; d(1) = 4.0_dp / 6.0_dp; du(1) = 2.0_dp / 6.0_dp
            dl(n) = 2.0_dp / 6.0_dp; d(n) = 4.0_dp / 6.0_dp; du(n) = 0.0_dp
        end if

        do i = 2, n
            factor = dl(i) / d(i - 1)
            d(i)   = d(i) - factor * du(i - 1)
            rhs(i) = rhs(i) - factor * rhs(i - 1)
        end do
        c(n) = rhs(n) / d(n)
        do i = n - 1, 1, -1
            c(i) = (rhs(i) - du(i) * c(i + 1)) / d(i)
        end do

        if (bc_mode == 0) then
            c(0)   = 2.0_dp * c(1) - c(2)
            c(n+1) = 2.0_dp * c(n) - c(n-1)
        else
            c(0)   = c(2)
            c(n+1) = c(n-1)
        end if
    end subroutine solve_tridiag_bspline

    subroutine prefilter_3d(arr)
        real(kind=dp), intent(inout) :: arr(0:nRadius+1, 0:nTheta+1, 0:nPhi+1)
        real(kind=dp) :: f1d(max(nRadius, max(nTheta, nPhi)))
        real(kind=dp) :: c1d(0:max(nRadius, max(nTheta, nPhi))+1)
        integer(kind=i4b) :: i, j, k

        ! Pass 1: radial (ln r, natural BC)
        do k = 1, nPhi
            do j = 1, nTheta
                f1d(1:nRadius) = arr(1:nRadius, j, k)
                call solve_tridiag_bspline(nRadius, f1d(1:nRadius), c1d(0:nRadius+1), 0)
                arr(0:nRadius+1, j, k) = c1d(0:nRadius+1)
            end do
        end do
        ! Pass 2: polar (eta = |z|/(|z|+rho), even symmetry BC at eta=0 and eta=1)
        do k = 1, nPhi
            do i = 0, nRadius + 1
                f1d(1:nTheta) = arr(i, 1:nTheta, k)
                call solve_tridiag_bspline(nTheta, f1d(1:nTheta), c1d(0:nTheta+1), 1)
                arr(i, 0:nTheta+1, k) = c1d(0:nTheta+1)
            end do
        end do
        ! Pass 3: azimuthal (xi = |y|/(|x|+|y|), even symmetry BC at xi=0 and xi=1)
        do j = 0, nTheta + 1
            do i = 0, nRadius + 1
                f1d(1:nPhi) = arr(i, j, 1:nPhi)
                call solve_tridiag_bspline(nPhi, f1d(1:nPhi), c1d(0:nPhi+1), 1)
                arr(i, j, 0:nPhi+1) = c1d(0:nPhi+1)
            end do
        end do
    end subroutine prefilter_3d

    subroutine ip_init_recip()
        use triaxpotent, only: tp_accel
        real(kind=dp) :: r_probe, r_test, vx, vy, vz, tx, ty, tz, hx, hy, hz
        real(kind=dp) :: err_core, err_d, dnorm
        real(kind=dp) :: dirs(3, 4), dx, dy, dz
        integer(kind=i4b) :: idir

        inv_etastep = 1.0_dp / etastep
        inv_xistep  = 1.0_dp / xistep
        inv_lnrstep = 1.0_dp / (rlogstep * log(10.0_dp))
        lnrminp     = rlogminp * log(10.0_dp)

        ! Sample pure triaxial MGE stellar force at r_probe = 0.5 * rmin
        ! (strictly inside rmin, avoiding inner_approx cancellation at r -> 0)
        r_probe = 0.7_dp * sqrt(rmin2) / sqrt(3.0_dp)
        call tp_accel(r_probe, r_probe, r_probe, vx, vy, vz)
        core_ax = -vx / r_probe
        core_ay = -vy / r_probe
        core_az = -vz / r_probe

        ! Verify harmonic core accuracy on pure MGE at r = rmin across 4 directions
        dirs(:, 1) = (/ 1.0_dp, 0.0_dp, 0.0_dp /)
        dirs(:, 2) = (/ 0.0_dp, 1.0_dp, 0.0_dp /)
        dirs(:, 3) = (/ 0.0_dp, 0.0_dp, 1.0_dp /)
        dirs(:, 4) = (/ 1.0_dp, 1.0_dp, 1.0_dp /) / sqrt(3.0_dp)
        r_test = sqrt(rmin2)
        err_core = 0.0_dp
        do idir = 1, 4
            dx = r_test * dirs(1, idir)
            dy = r_test * dirs(2, idir)
            dz = r_test * dirs(3, idir)
            call tp_accel(dx, dy, dz, tx, ty, tz)
            hx = -core_ax * dx
            hy = -core_ay * dy
            hz = -core_az * dz
            dnorm = sqrt(tx*tx + ty*ty + tz*tz)
            if (dnorm > 0.0_dp) then
                err_d = sqrt((tx - hx)**2 + (ty - hy)**2 + (tz - hz)**2) / dnorm
                err_core = max(err_core, err_d)
            end if
        end do
        use_harmonic_core = (err_core < 1.0e-4_dp)
        print "(A,ES10.2,A,L1)", "  * Pure-MGE harmonic core err at rmin=", err_core, &
            " enabled=", use_harmonic_core
    end subroutine ip_init_recip

    subroutine ip_setup_grid()
        use initial_parameters, only: sigobs_km, rlogmax, conversion_factor, rlogmin
        use triaxpotent, only: tp_accel, sigintr_km
        integer(kind=i4b) :: i, j, k
        real(kind=dp) :: x, y, z, r, r3, eta, xi, rho, s_th, c_th, s_ph, c_ph, sc
        real(kind=dp) :: vx, vy, vz, rlogpolmax, tinyval
        real(kind=sp) :: time1, time2

        print *, " Setting up C2 tricubic B-spline grid:", nRadius, nTheta, nPhi
        call cpu_time(time1)

        ! Exact Legacy radial domain: rlogmin and rlogmax are ALREADY in log10(km)!
        rmin2 = (minval(sigobs_km) / 10.0_dp)**2
        rmin2 = min((10.0_dp**rlogmin * 0.01_dp)**2, rmin2)
        rmax2 = (maxval(sigintr_km) * 6.0_dp)**2
        rmax2 = max((10.0_dp**rlogmax * 1.05_dp)**2, rmax2 * 2.0_dp)
        rc3   = (minval(sigobs_km))**3

        rlogminp   = log10(sqrt(rmin2))
        rlogpolmax = log10(sqrt(rmax2))
        rlogstep   = (rlogpolmax - rlogminp) / dble(nRadius - 1)
        etastep    = 1.0_dp / dble(nTheta - 1)
        xistep     = 1.0_dp / dble(nPhi - 1)

        print "(A,ES12.4,A,ES12.4,A,F8.5)", "  * Grid domain [arcsec]: rmin=", &
            sqrt(rmin2)/conversion_factor, " rmax=", sqrt(rmax2)/conversion_factor, &
            " rlogstep=", rlogstep
        if (rlogpolmax <= rlogminp .or. rlogstep > 0.05_dp) then
            error stop "interpolpot: invalid radial grid span or step (unit mismatch?)"
        end if

        tinyval = 1.0e-6_dp
        cx = 0.0_dp; cy = 0.0_dp; cz = 0.0_dp

        !$OMP PARALLEL DO COLLAPSE(2) SCHEDULE(DYNAMIC) &
        !$OMP PRIVATE(k, j, i, xi, c_ph, s_ph, eta, c_th, s_th, r, r3, sc, rho, x, y, z, vx, vy, vz)
        do k = 1, nPhi
            do j = 1, nTheta
                xi = dble(k - 1) * xistep
                if (k == 1)    xi = tinyval
                if (k == nPhi) xi = 1.0_dp - tinyval
                c_ph = (1.0_dp - xi) / sqrt(xi*xi + (1.0_dp - xi)**2)
                s_ph = xi / sqrt(xi*xi + (1.0_dp - xi)**2)
                eta = dble(j - 1) * etastep
                if (j == 1)      eta = tinyval
                if (j == nTheta) eta = 1.0_dp - tinyval
                c_th = eta / sqrt(eta*eta + (1.0_dp - eta)**2)
                s_th = (1.0_dp - eta) / sqrt(eta*eta + (1.0_dp - eta)**2)
                do i = 1, nRadius
                    r  = 10.0_dp**(rlogminp + dble(i - 1) * rlogstep)
                    r3 = r * r * r
                    sc = rc3 + r3
                    rho = r * s_th
                    x = rho * c_ph
                    y = rho * s_ph
                    z = r * c_th
                    call tp_accel(x, y, z, vx, vy, vz)
                    cx(i, j, k) = sc * (-vx / x)
                    cy(i, j, k) = sc * (-vy / y)
                    cz(i, j, k) = sc * (-vz / z)
                end do
            end do
        end do

        call prefilter_3d(cx)
        call prefilter_3d(cy)
        call prefilter_3d(cz)

        count_Rmin = 0_8
        count_Rmax = 0_8

        call cpu_time(time2)
        print *, "  * Tricubic B-spline grid build time:", time2 - time1, " sec"
    end subroutine ip_setup_grid

    subroutine ip_testaccuracy(error)
        use dmpotent, only: dm_accel
        integer(kind=i4b), intent(out) :: error
        integer(kind=i4b) :: b, i, nbins, nper, ntot
        real(kind=dp) :: r_lo, r_hi, lr_lo, lr_hi, r, th, ph, x, y, z
        real(kind=dp) :: vx, vy, vz, ix, iy, iz, t1, t2, err, maxdiff, meandiff, bmax
        error = 0
        maxdiff = 0.0_dp
        meandiff = 0.0_dp
        nbins = 7
        nper  = 400
        ntot  = 0

        ! Stratified test: bin 0 tests inside rmin; bins 1..6 partition [rmin, rmax] in log r
        do b = 0, nbins - 1
            if (b == 0) then
                lr_lo = rlogminp - 1.0_dp
                lr_hi = rlogminp
            else
                lr_lo = rlogminp + dble(b - 1) * (dble(nRadius - 1) * rlogstep) / dble(nbins - 1)
                lr_hi = rlogminp + dble(b)     * (dble(nRadius - 1) * rlogstep) / dble(nbins - 1)
            end if
            bmax = 0.0_dp
            do i = 1, nper
                r  = 10.0_dp**(lr_lo + (lr_hi - lr_lo) * (dble(mod(i*997 + b*31, nper)) + 0.5_dp) / dble(nper))
                th = pio2_d * (dble(mod(i*613 + b*17, nper)) + 0.5_dp) / dble(nper)
                ph = pio2_d * (dble(mod(i*389 + b*23, nper)) + 0.5_dp) / dble(nper)
                x = r * sin(th) * cos(ph)
                y = r * sin(th) * sin(ph)
                z = r * cos(th)
                call dm_accel(x, y, z, vx, vy, vz)
                call ip_accel(x, y, z, ix, iy, iz)
                t1 = sqrt((vx - ix)**2 + (vy - iy)**2 + (vz - iz)**2)
                t2 = sqrt(vx*vx + vy*vy + vz*vz)
                if (t2 > 0.0_dp) then
                    err = t1 / t2
                    bmax = max(bmax, err)
                    maxdiff = max(maxdiff, err)
                    meandiff = meandiff + err
                    ntot = ntot + 1
                end if
            end do
        end do
        meandiff = meandiff / dble(max(ntot, 1))
        print "(A,ES11.3,A,ES11.3)", "  * Tricubic B-spline stratified test: max_err=", maxdiff, " mean_err=", meandiff
        if (maxdiff > 1.0e-4_dp .or. meandiff > 1.0e-5_dp) error = 1
    end subroutine ip_testaccuracy

    subroutine ip_accel(x, y, z, vx, vy, vz)
        use triaxpotent, only: tp_accel
        use dmpotent, only: bh_and_dm_accel
        real(kind=dp), intent(in)  :: x, y, z
        real(kind=dp), intent(out) :: vx, vy, vz
        real(kind=dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(kind=dp) :: rf, ef, xf, omr, ome, omx, inv_sc
        real(kind=dp) :: wr0, wr1, wr2, wr3, we(0:3), wx(0:3), w, sx, sy, sz
        integer(kind=i4b) :: ir, ie, ix, je, kx

        r2 = x*x + y*y + z*z
        if (r2 > rmin2 .and. r2 < rmax2) then
            ax = abs(x); ay = abs(y); az = abs(z)
            rho  = sqrt(x*x + y*y)
            rval = sqrt(r2)
            eta  = az / (az + rho)
            if (ax + ay > 0.0_dp) then
                xi = ay / (ax + ay)
            else
                xi = 0.0_dp
            end if

            u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep
            u_e = eta * inv_etastep
            u_x = xi  * inv_xistep

            ir = min(max(int(u_r) + 1, 1), nRadius - 1)
            ie = min(max(int(u_e) + 1, 1), nTheta - 1)
            ix = min(max(int(u_x) + 1, 1), nPhi - 1)

            rf = u_r - dble(ir - 1); omr = 1.0_dp - rf
            ef = u_e - dble(ie - 1); ome = 1.0_dp - ef
            xf = u_x - dble(ix - 1); omx = 1.0_dp - xf

            wr0 = (omr*omr*omr) * (1.0_dp/6.0_dp)
            wr1 = ((3.0_dp*rf - 6.0_dp)*rf*rf + 4.0_dp) * (1.0_dp/6.0_dp)
            wr2 = (((-3.0_dp*rf + 3.0_dp)*rf + 3.0_dp)*rf + 1.0_dp) * (1.0_dp/6.0_dp)
            wr3 = (rf*rf*rf) * (1.0_dp/6.0_dp)

            we(0) = (ome*ome*ome) * (1.0_dp/6.0_dp)
            we(1) = ((3.0_dp*ef - 6.0_dp)*ef*ef + 4.0_dp) * (1.0_dp/6.0_dp)
            we(2) = (((-3.0_dp*ef + 3.0_dp)*ef + 3.0_dp)*ef + 1.0_dp) * (1.0_dp/6.0_dp)
            we(3) = (ef*ef*ef) * (1.0_dp/6.0_dp)

            wx(0) = (omx*omx*omx) * (1.0_dp/6.0_dp)
            wx(1) = ((3.0_dp*xf - 6.0_dp)*xf*xf + 4.0_dp) * (1.0_dp/6.0_dp)
            wx(2) = (((-3.0_dp*xf + 3.0_dp)*xf + 3.0_dp)*xf + 1.0_dp) * (1.0_dp/6.0_dp)
            wx(3) = (xf*xf*xf) * (1.0_dp/6.0_dp)

            sx = 0.0_dp; sy = 0.0_dp; sz = 0.0_dp
            do kx = 0, 3
                do je = 0, 3
                    w = wx(kx) * we(je)
                    sx = sx + w * (wr0*cx(ir-1, ie-1+je, ix-1+kx) + wr1*cx(ir, ie-1+je, ix-1+kx) &
                                 + wr2*cx(ir+1, ie-1+je, ix-1+kx) + wr3*cx(ir+2, ie-1+je, ix-1+kx))
                    sy = sy + w * (wr0*cy(ir-1, ie-1+je, ix-1+kx) + wr1*cy(ir, ie-1+je, ix-1+kx) &
                                 + wr2*cy(ir+1, ie-1+je, ix-1+kx) + wr3*cy(ir+2, ie-1+je, ix-1+kx))
                    sz = sz + w * (wr0*cz(ir-1, ie-1+je, ix-1+kx) + wr1*cz(ir, ie-1+je, ix-1+kx) &
                                 + wr2*cz(ir+1, ie-1+je, ix-1+kx) + wr3*cz(ir+2, ie-1+je, ix-1+kx))
                end do
            end do

            inv_sc = -1.0_dp / (rc3 + r2 * rval)
            vx = x * sx * inv_sc
            vy = y * sy * inv_sc
            vz = z * sz * inv_sc
        else if (r2 <= rmin2 .and. use_harmonic_core) then
            count_Rmin = count_Rmin + 1_8
            vx = -core_ax * x
            vy = -core_ay * y
            vz = -core_az * z
        else
            if (r2 <= rmin2) then
                count_Rmin = count_Rmin + 1_8
            else
                count_Rmax = count_Rmax + 1_8
            end if
            call tp_accel(x, y, z, vx, vy, vz)
        end if
        call bh_and_dm_accel(x, y, z, r2, vx, vy, vz)
    end subroutine ip_accel

    subroutine ip_potent(x, y, z, pot)
        use dmpotent, only: dm_potent
        real(kind=dp), intent(in) :: x, y, z
        real(kind=dp), intent(out) :: pot
        call dm_potent(x, y, z, pot)
    end subroutine ip_potent

    subroutine ip_save()
        integer(kind=i4b) :: pid, ios
        character(len=64) :: tmpname
        pid = getpid()
        write (tmpname, "(A,I0)") "interpolgrid_v3.tmp.", pid
        open (unit=35, file=trim(tmpname), status="replace", action="write", form="unformatted")
        write (unit=35) GRID_MAGIC, nRadius, nTheta, nPhi
        write (unit=35) 7_i4b, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        write (unit=35) cx(:, :, :), cy(:, :, :), cz(:, :, :)
        close (unit=35)
        call rename(trim(tmpname), "interpolgrid_v3", ios)
        if (ios /= 0) then
            ! Fallback if rename failed due to race
            open (unit=35, file="interpolgrid_v3", status="replace", action="write", form="unformatted")
            write (unit=35) GRID_MAGIC, nRadius, nTheta, nPhi
            write (unit=35) 7_i4b, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
            write (unit=35) cx(:, :, :), cy(:, :, :), cz(:, :, :)
            close (unit=35)
        end if
    end subroutine ip_save

    subroutine ip_read(error)
        integer(kind=i4b), intent(out) :: error
        integer(kind=i4b) :: magic, t1, t2, t3, np
        error = 0
        open (unit=34, file="interpolgrid_v3", status="old", position="rewind", &
              action="read", form="unformatted", iostat=error)
        if (error /= 0) return
        read (unit=34, iostat=error) magic, t1, t2, t3
        if (error /= 0 .or. magic /= GRID_MAGIC .or. t1 /= nRadius .or. t2 /= nTheta .or. t3 /= nPhi) then
            close (unit=34)
            error = 1
            return
        end if
        read (unit=34, iostat=error) np, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        if (error /= 0 .or. np /= 7) then
            close (unit=34)
            error = 1
            return
        end if
        read (unit=34, iostat=error) cx(:, :, :), cy(:, :, :), cz(:, :, :)
        close (unit=34)
    end subroutine ip_read

    subroutine ip_export_c(pcx, pcy, pcz, o_inv_lnr, o_lnrmin, o_inv_eta, o_inv_xi, &
                           o_rmin2, o_rmax2, o_rc3, o_cax, o_cay, o_caz, o_hcore)
        use iso_c_binding, only: c_ptr, c_loc, c_double, c_int
        type(c_ptr), intent(out) :: pcx, pcy, pcz
        real(c_double), intent(out) :: o_inv_lnr, o_lnrmin, o_inv_eta, o_inv_xi
        real(c_double), intent(out) :: o_rmin2, o_rmax2, o_rc3, o_cax, o_cay, o_caz
        integer(c_int), intent(out) :: o_hcore
        pcx = c_loc(cx(0, 0, 0))
        pcy = c_loc(cy(0, 0, 0))
        pcz = c_loc(cz(0, 0, 0))
        o_inv_lnr = inv_lnrstep
        o_lnrmin = lnrminp
        o_inv_eta = inv_etastep
        o_inv_xi = inv_xistep
        o_rmin2 = rmin2
        o_rmax2 = rmax2
        o_rc3 = rc3
        o_cax = core_ax
        o_cay = core_ay
        o_caz = core_az
        o_hcore = merge(1_c_int, 0_c_int, use_harmonic_core)
    end subroutine ip_export_c

end module interpolpot
