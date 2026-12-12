module interpolpot
    use numeric_kinds
    implicit none
    private

    public :: ip_potent, ip_accel, ip_setup, ip_setup_bar, ip_stop

    integer(kind=i4b), private, parameter :: nRadius = 512, nTheta = 32, nPhi = 32
    real(kind=dp), private, allocatable, dimension(:, :, :, :) :: grid
    real(kind=dp), private :: etastep, xistep, rlogstep, rlogminp, rmin2, rmax2
    real(kind=dp), private :: inv_etastep, inv_xistep, inv_lnrstep, lnrminp, rc3
    real(kind=dp), private :: core_ax, core_ay, core_az
    integer(kind=8), private :: count_Rmin = 0, count_Rmax = 0

contains

    subroutine ip_setup()
        use dmpotent, only: dm_setup
        use triaxpotent, only: tp_setup
        integer(kind=i4b) :: error
        error = 1
        allocate (grid(3, nradius, ntheta, nphi))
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
            if (error /= 0) stop "failed to setup interpolation grid"
        end if
        print *, "  * Potential interpolation setup (C1 cubic, analytic BH)"
    end subroutine ip_setup

    subroutine ip_setup_bar()
        use dmpotent, only: dm_setup
        use triaxpotent, only: tp_setup_bar
        integer(kind=i4b) :: error
        error = 1
        allocate (grid(3, nradius, ntheta, nphi))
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
            if (error /= 0) stop "failed to setup interpolation grid"
        end if
        print *, "  * Potential interpolation setup (C1 cubic, analytic BH, bar)"
    end subroutine ip_setup_bar

    subroutine ip_stop()
        use dmpotent, only: dm_stop
        print *, "  * Number of times inside rmin:", count_Rmin
        print *, "  * Number of times outside rmax:", count_Rmax
        deallocate (grid)
        call dm_stop()
    end subroutine ip_stop

    subroutine ip_init_recip()
        use dmpotent, only: dm_accel_nobh
        real(kind=dp) :: r_probe, vx, vy, vz
        inv_etastep = 1.0_dp / etastep
        inv_xistep  = 1.0_dp / xistep
        inv_lnrstep = 1.0_dp / (rlogstep * log(10.0_dp))
        lnrminp     = rlogminp * log(10.0_dp)
        r_probe = 1.0e-3_dp * sqrt(rmin2)
        call dm_accel_nobh(r_probe, r_probe, r_probe, vx, vy, vz)
        core_ax = -vx / r_probe
        core_ay = -vy / r_probe
        core_az = -vz / r_probe
    end subroutine ip_init_recip

    subroutine ip_setup_grid()
        use initial_parameters, only: sigobs_km, rlogmax, conversion_factor, rlogmin
        use dmpotent, only: dm_accel_nobh
        use triaxpotent, only: sigintr_km
        integer(kind=i4b) :: i, j, k
        real(kind=dp) :: x, y, z, r, r3, eta, xi, rho, s_th, c_th, s_ph, c_ph, sc
        real(kind=dp) :: vx, vy, vz, rlogpolmax, tinyval
        real(kind=sp) :: time1, time2

        print *, " Setting up cubic interpolating grid:", nradius, ntheta, nphi
        call cpu_time(time1)

        rmin2 = (minval(sigobs_km)/10.0_dp)**2
        rmax2 = (max(maxval(sigintr_km)*10.0_dp, 10.0_dp**(rlogmax + 1.0_dp)*conversion_factor))**2
        rc3   = (minval(sigobs_km))**3

        rlogminp   = min(log10(minval(sigobs_km)/10.0_dp), rlogmin + log10(conversion_factor) - 2.0_dp)
        rlogpolmax = log10(sqrt(rmax2))
        rmin2      = (10.0_dp**rlogminp)**2

        rlogstep = (rlogpolmax - rlogminp) / (nRadius - 1.0_dp)
        etastep  = 1.0_dp / (nTheta - 1.0_dp)
        xistep   = 1.0_dp / (nPhi - 1.0_dp)
        tinyval  = 1.0e-7_dp

        do k = 1, nPhi
            xi = (k - 1) * xistep
            if (k == 1)    xi = tinyval
            if (k == nPhi) xi = 1.0_dp - tinyval
            c_ph = (1.0_dp - xi) / sqrt(xi*xi + (1.0_dp - xi)**2)
            s_ph = xi / sqrt(xi*xi + (1.0_dp - xi)**2)
            do j = 1, nTheta
                eta = (j - 1) * etastep
                if (j == 1)      eta = tinyval
                if (j == nTheta) eta = 1.0_dp - tinyval
                c_th = eta / sqrt(eta*eta + (1.0_dp - eta)**2)
                s_th = (1.0_dp - eta) / sqrt(eta*eta + (1.0_dp - eta)**2)
                do i = 1, nRadius
                    r  = 10.0_dp**(rlogminp + (i - 1) * rlogstep)
                    r3 = r * r * r
                    sc = rc3 + r3
                    rho = r * s_th
                    x = rho * c_ph
                    y = rho * s_ph
                    z = r * c_th
                    call dm_accel_nobh(x, y, z, vx, vy, vz)
                    grid(1, i, j, k) = sc * (-vx / x)
                    grid(2, i, j, k) = sc * (-vy / y)
                    grid(3, i, j, k) = sc * (-vz / z)
                end do
            end do
        end do

        call cpu_time(time2)
        print *, "  * Cubic grid build time:", time2 - time1, " sec"
    end subroutine ip_setup_grid

    subroutine ip_testaccuracy(error)
        use dmpotent, only: dm_accel_nobh, bh_accel
        integer(kind=i4b), intent(out) :: error
        integer(kind=i4b) :: i, ntest
        real(kind=dp) :: r, th, ph, x, y, z, vx, vy, vz, ix, iy, iz, t1, t2, maxdiff, meandiff
        error = 0
        maxdiff = 0.0_dp
        meandiff = 0.0_dp
        ntest = 5000
        do i = 1, ntest
            r  = 10.0_dp**(rlogminp + (nradius - 1) * rlogstep * (dble(mod(i*997, ntest)) + 0.5_dp) / dble(ntest))
            th = pio2_d * (dble(mod(i*613, ntest)) + 0.5_dp) / dble(ntest)
            ph = pio2_d * (dble(mod(i*389, ntest)) + 0.5_dp) / dble(ntest)
            x = r * sin(th) * cos(ph)
            y = r * sin(th) * sin(ph)
            z = r * cos(th)
            call dm_accel_nobh(x, y, z, vx, vy, vz)
            call bh_accel(x, y, z, r*r, vx, vy, vz)
            call ip_accel(x, y, z, ix, iy, iz)
            t1 = sqrt((vx - ix)**2 + (vy - iy)**2 + (vz - iz)**2)
            t2 = sqrt(vx*vx + vy*vy + vz*vz)
            if (t2 > 0.0_dp) then
                maxdiff = max(maxdiff, t1 / t2)
                meandiff = meandiff + t1 / t2
            end if
        end do
        meandiff = meandiff / dble(ntest)
        print "(A,ES11.3,A,ES11.3)", "  * Cubic grid accuracy test: max_err=", maxdiff, " mean_err=", meandiff
        if (maxdiff > 1.0e-2_dp .or. meandiff > 1.0e-3_dp) error = 1
    end subroutine ip_testaccuracy

    subroutine ip_accel(x, y, z, vx, vy, vz)
        use dmpotent, only: dm_accel_nobh, bh_accel
        real(kind=dp), intent(in)  :: x, y, z
        real(kind=dp), intent(out) :: vx, vy, vz
        real(kind=dp) :: r2, rval, rho, ax, ay, az, eta, xi, u_r, u_e, u_x
        real(kind=dp) :: rf, ef, xf, om_e, om_x, w00, w01, w10, w11
        real(kind=dp) :: s2, s3, cm1, c0, c1, c2, om_r, inv_sc
        real(kind=dp) :: g00(3), g01(3), g10(3), g11(3), acc(3)
        integer(kind=i4b) :: ir, ie, ix

        r2 = x*x + y*y + z*z
        if (r2 > rmin2 .and. r2 < rmax2) then
            ax = abs(x); ay = abs(y); az = abs(z)
            rho = sqrt(x*x + y*y)
            rval = sqrt(r2)
            eta = az / (az + rho)
            if (ax + ay > 0.0_dp) then
                xi = ay / (ax + ay)
            else
                xi = 0.0_dp
            end if

            u_e = eta * inv_etastep
            u_x = xi  * inv_xistep
            u_r = (0.5_dp * log(r2) - lnrminp) * inv_lnrstep

            ie = int(u_e) + 1
            if (ie >= ntheta) ie = ntheta - 1
            ix = int(u_x) + 1
            if (ix >= nphi) ix = nphi - 1
            ir = int(u_r) + 1
            if (ir >= nradius) ir = nradius - 1

            ef = u_e - dble(ie - 1)
            xf = u_x - dble(ix - 1)
            rf = u_r - dble(ir - 1)

            om_x = 1.0_dp - xf
            om_e = 1.0_dp - ef
            w00 = om_x * om_e
            w01 = om_x * ef
            w10 = xf * om_e
            w11 = xf * ef

            if (ir >= 2 .and. ir <= nradius - 2) then
                s2 = rf * rf
                s3 = s2 * rf
                cm1 = -0.5_dp * s3 +        s2 - 0.5_dp * rf
                c0  =  1.5_dp * s3 - 2.5_dp * s2 + 1.0_dp
                c1  = -1.5_dp * s3 + 2.0_dp * s2 + 0.5_dp * rf
                c2  =  0.5_dp * s3 - 0.5_dp * s2
                g00 = cm1*grid(:, ir-1, ie,   ix  ) + c0*grid(:, ir, ie,   ix  ) &
                    + c1*grid(:, ir+1, ie,   ix  ) + c2*grid(:, ir+2, ie,   ix  )
                g01 = cm1*grid(:, ir-1, ie+1, ix  ) + c0*grid(:, ir, ie+1, ix  ) &
                    + c1*grid(:, ir+1, ie+1, ix  ) + c2*grid(:, ir+2, ie+1, ix  )
                g10 = cm1*grid(:, ir-1, ie,   ix+1) + c0*grid(:, ir, ie,   ix+1) &
                    + c1*grid(:, ir+1, ie,   ix+1) + c2*grid(:, ir+2, ie,   ix+1)
                g11 = cm1*grid(:, ir-1, ie+1, ix+1) + c0*grid(:, ir, ie+1, ix+1) &
                    + c1*grid(:, ir+1, ie+1, ix+1) + c2*grid(:, ir+2, ie+1, ix+1)
                acc = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11
            else
                om_r = 1.0_dp - rf
                g00 = om_r*grid(:, ir, ie,   ix  ) + rf*grid(:, ir+1, ie,   ix  )
                g01 = om_r*grid(:, ir, ie+1, ix  ) + rf*grid(:, ir+1, ie+1, ix  )
                g10 = om_r*grid(:, ir, ie,   ix+1) + rf*grid(:, ir+1, ie,   ix+1)
                g11 = om_r*grid(:, ir, ie+1, ix+1) + rf*grid(:, ir+1, ie+1, ix+1)
                acc = w00 * g00 + w01 * g01 + w10 * g10 + w11 * g11
            end if

            inv_sc = -1.0_dp / (rc3 + r2 * rval)
            vx = x * acc(1) * inv_sc
            vy = y * acc(2) * inv_sc
            vz = z * acc(3) * inv_sc
        else if (r2 <= rmin2) then
            count_Rmin = count_Rmin + 1_8
            vx = -core_ax * x
            vy = -core_ay * y
            vz = -core_az * z
        else
            count_Rmax = count_Rmax + 1_8
            call dm_accel_nobh(x, y, z, vx, vy, vz)
        end if
        call bh_accel(x, y, z, r2, vx, vy, vz)
    end subroutine ip_accel

    subroutine ip_potent(x, y, z, pot)
        use dmpotent, only: dm_potent
        real(kind=dp), intent(in) :: x, y, z
        real(kind=dp), intent(out) :: pot
        call dm_potent(x, y, z, pot)
    end subroutine ip_potent

    subroutine ip_save()
        open (unit=35, file="interpolgrid_v2", status="replace", action="write", form="unformatted")
        write (unit=35) 314_i4b, nradius, ntheta, nphi
        write (unit=35) 7_i4b, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        write (unit=35) grid(:, :, :, :)
        close (unit=35)
    end subroutine ip_save

    subroutine ip_read(error)
        integer(kind=i4b), intent(out) :: error
        integer(kind=i4b) :: t1, t2, t3, t4
        open (unit=34, file="interpolgrid_v2", status="old", position="rewind", &
              action="read", form="unformatted", iostat=error)
        if (error == 0) read (unit=34, iostat=error) t1, t2, t3, t4
        if (error /= 0 .or. t1 /= 314 .or. t2 /= nradius .or. t3 /= ntheta .or. t4 /= nphi) error = 1
        if (error == 0) read (unit=34, iostat=error) t1, etastep, xistep, rlogstep, rlogminp, rmin2, rmax2, rc3
        if (error /= 0 .or. t1 /= 7) error = 1
        if (error == 0) read (unit=34, iostat=error) grid(:, :, :, :)
        close (unit=34)
    end subroutine ip_read

end module interpolpot
