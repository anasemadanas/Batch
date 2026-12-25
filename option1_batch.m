clear; clc; close all;

T = @(b) 0.0005 * (b.^2) + 0.02 * b + 0.45;

budgets  = [2.0, 3.0];
a_init   = 1.0;
b_init   = 100.0;
tol      = 1e-6;
max_iter = 100;

fprintf('========================================================================================\n');
fprintf('        OPTION 1: BATCH SIZE OPTIMIZATION (BISECTION vs. FALSE POSITION)\n');
fprintf('========================================================================================\n\n');

bis_hist_all = cell(1, 2);
fp_hist_all  = cell(1, 2);
roots_found  = zeros(1, 2);

for s = 1:length(budgets)
    B = budgets(s);
    f = @(b) T(b) - B;
    
    if f(a_init) * f(b_init) >= 0
        error('Invalid initial bracket for B = %.1f s', B);
    end
    
    [root_bis, res_bis, iter_bis, hist_bis] = run_bisection(f, a_init, b_init, tol, max_iter);
    [root_fp,  res_fp,  iter_fp,  hist_fp]  = run_false_position(f, a_init, b_init, tol, max_iter);
    
    root_ref = fzero(f, [a_init, b_init]);
    
    bis_hist_all{s} = hist_bis;
    fp_hist_all{s}  = hist_fp;
    roots_found(s)  = root_bis;
    
    b_feas = floor(root_bis);
    b_next = b_feas + 1;
    
    fprintf('--- SCENARIO %d: Latency Budget B = %.1f seconds ---\n', s, B);
    fprintf('Initial Bracket: f(%.0f) = %+.6f s | f(%.0f) = %+.6f s\n', ...
            a_init, f(a_init), b_init, f(b_init));
    fprintf('Independent Reference (fzero): b* = %.6f records\n', root_ref);
    fprintf('%-15s | %-12s | %-14s | %-10s | %-10s\n', ...
            'Method', 'Est. Root', 'Final Residual', 'Iterations', 'Feasible b');
    fprintf('------------------------------------------------------------------------\n');
    fprintf('%-15s | %12.6f | %+14.6e | %10d | %10d\n', ...
            'Bisection', root_bis, res_bis, iter_bis, b_feas);
    fprintf('%-15s | %12.6f | %+14.6e | %10d | %10d\n', ...
            'False Position', root_fp, res_fp, iter_fp, b_feas);
    fprintf('Boundary Check: T(%d) = %.6f s (<= %.1fs) | T(%d) = %.6f s (> %.1fs)\n\n', ...
            b_feas, T(b_feas), B, b_next, T(b_next), B);
    
    fprintf('>>> First 2 Iterations (Scenario %d, B = %.1f s):\n', s, B);
    fprintf('Bisection Iter 1: [%.5f, %.5f] -> x_r = %.5f, f = %+.6f, rel_err = ---,      next = [%.5f, %.5f]\n', ...
            hist_bis(1,2), hist_bis(1,3), hist_bis(1,4), hist_bis(1,5), hist_bis(1,7), hist_bis(1,8));
    fprintf('Bisection Iter 2: [%.5f, %.5f] -> x_r = %.5f, f = %+.6f, rel_err = %.4f%%, next = [%.5f, %.5f]\n', ...
            hist_bis(2,2), hist_bis(2,3), hist_bis(2,4), hist_bis(2,5), hist_bis(2,6), hist_bis(2,7), hist_bis(2,8));
    fprintf('False Pos Iter 1: [%.5f, %.5f] -> x_r = %.5f, f = %+.6f, rel_err = ---,      next = [%.5f, %.5f]\n', ...
            hist_fp(1,2),  hist_fp(1,3),  hist_fp(1,4),  hist_fp(1,5),  hist_fp(1,7),  hist_fp(1,8));
    fprintf('False Pos Iter 2: [%.5f, %.5f] -> x_r = %.5f, f = %+.6f, rel_err = %.4f%%, next = [%.5f, %.5f]\n\n', ...
            hist_fp(2,2),  hist_fp(2,3),  hist_fp(2,4),  hist_fp(2,5),  hist_fp(2,6),  hist_fp(2,7),  hist_fp(2,8));
end

b_grid = linspace(1, 100, 400);
figure('Color', 'w', 'Position', [100, 100, 800, 480]);
plot(b_grid, T(b_grid), 'k-', 'LineWidth', 2.2); hold on;
yline(2.0, 'b--', 'LineWidth', 1.8);
yline(3.0, 'r--', 'LineWidth', 1.8);
plot(roots_found, budgets, 'ko', 'MarkerFaceColor', 'g', 'MarkerSize', 8);
grid on;
xlabel('Batch Size b (records)', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Processing Runtime T(b) (seconds)', 'FontSize', 11, 'FontWeight', 'bold');
title('Batch Processing Runtime T(b) vs. Batch Size b', 'FontSize', 13, 'FontWeight', 'bold');
legend('T(b) = 0.0005b^2 + 0.02b + 0.45', 'Budget B_1 = 2.0 s', 'Budget B_2 = 3.0 s', ...
       'Continuous Roots', 'Location', 'northwest');
hold off;

figure('Color', 'w', 'Position', [150, 150, 800, 480]);
semilogy(bis_hist_all{1}(:,1), abs(bis_hist_all{1}(:,5)), 'b-o',  'LineWidth', 1.6); hold on;
semilogy(fp_hist_all{1}(:,1),  abs(fp_hist_all{1}(:,5)),  'b--s', 'LineWidth', 1.6);
semilogy(bis_hist_all{2}(:,1), abs(bis_hist_all{2}(:,5)), 'r-^',  'LineWidth', 1.6);
semilogy(fp_hist_all{2}(:,1),  abs(fp_hist_all{2}(:,5)),  'r--d', 'LineWidth', 1.6);
yline(tol, 'k:', 'LineWidth', 1.5);
grid on;
xlabel('Iteration Number (k)', 'FontSize', 11, 'FontWeight', 'bold');
ylabel('Absolute Residual |f_B(b_k)| (seconds)', 'FontSize', 11, 'FontWeight', 'bold');
title('Residual Convergence vs. Iteration', 'FontSize', 13, 'FontWeight', 'bold');
legend('Bisection (B=2s)', 'False Position (B=2s)', ...
       'Bisection (B=3s)', 'False Position (B=3s)', ...
       'Tolerance (10^{-6} s)', 'Location', 'northeast');
hold off;

function [root, res, iter, history] = run_bisection(f, xl, xu, tol, max_iter)
    fl = f(xl);
    history = [];
    xr_old = NaN;
    for k = 1:max_iter
        xl_old = xl; xu_old = xu;
        xr = (xl + xu) / 2;
        fr = f(xr);
        
        if k == 1
            ea = NaN;
        else
            ea = abs((xr - xr_old) / xr) * 100;
        end
        
        if abs(fr) <= tol
            history = [history; k, xl_old, xu_old, xr, fr, ea, xl, xu];
            break;
        end
        
        if fl * fr < 0
            xu = xr;
        else
            xl = xr;
            fl = fr;
        end
        
        history = [history; k, xl_old, xu_old, xr, fr, ea, xl, xu];
        xr_old = xr;
    end
    root = xr; res = fr; iter = k;
end

function [root, res, iter, history] = run_false_position(f, xl, xu, tol, max_iter)
    fl = f(xl); fu = f(xu);
    history = [];
    xr_old = NaN;
    for k = 1:max_iter
        xl_old = xl; xu_old = xu;
        xr = xl - fl * (xu - xl) / (fu - fl);
        fr = f(xr);
        
        if k == 1
            ea = NaN;
        else
            ea = abs((xr - xr_old) / xr) * 100;
        end
        
        if abs(fr) <= tol
            history = [history; k, xl_old, xu_old, xr, fr, ea, xl, xu];
            break;
        end
        
        if fl * fr < 0
            xu = xr; fu = fr;
        else
            xl = xr; fl = fr;
        end
        
        history = [history; k, xl_old, xu_old, xr, fr, ea, xl, xu];
        xr_old = xr;
    end
    root = xr; res = fr; iter = k;
end
