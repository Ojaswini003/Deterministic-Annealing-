


% Run both scripts
A_5; % Baseline DA
A_6; % fmincon DA

% Load results
load('A5_results.mat', 'Y_base', 'P_base', 'obj_base', 'X');
load('A6_results.mat', 'Y_fmincon', 'P_fmincon', 'obj_fmincon');


% 1. Compare Objective Function Values
disp(['Baseline DA (A_5) Objective Value: ', num2str(obj_base)]);
disp(['fmincon DA (A_6) Objective Value: ', num2str(obj_fmincon)]);

% 2. Plot Clustering Solutions
figure(3);
scatter(X(:,1), X(:,2), 10, 'b.', 'DisplayName', 'Data'); hold on;
scatter(Y_fmincon(:,1), Y_fmincon(:,2), 100, 'r*', 'LineWidth', 2, 'DisplayName', 'fmincon Centroids');
scatter(Y_base(:,1), Y_base(:,2), 100, 'g^', 'LineWidth', 2, 'DisplayName', 'Baseline Centroids');
title('Clustering Comparison: A_5 vs A_6'); xlabel('X1'); ylabel('X2');
legend('show'); hold off;
saveas(gcf, 'comparison_plot.png');

% Check probability convergence
disp('Max probabilities per point (fmincon):');
disp(max(P_fmincon, [], 2));
disp('Max probabilities per point (Baseline):');
disp(max(P_base, [], 2));